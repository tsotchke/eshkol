#if defined(__STRICT_ANSI__) && !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eshkol/backend/vm_host_ops.h"

#if defined(__EMSCRIPTEN__)
#include <emscripten/emscripten.h>
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#endif
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__EMSCRIPTEN__)
/* Browser code opts into a private MEMFS workspace explicitly.  Keeping this
 * check closed by default preserves the embedded denial policy. */
EM_JS(int, vm_guest_fs_enabled, (), {
    var value = typeof Module !== 'undefined' ? Module['eshkolGuestFilesystem'] : 0;
    return value && value !== false ? 1 : 0;
});

EM_JS(int, vm_guest_fs_sync, (const char* root), {
    var files = typeof Module !== 'undefined' ? Module['eshkolFiles'] : 0;
    if (!files || typeof FS === 'undefined') return 1;
    var base = UTF8ToString(root);
    function normalize(value) {
        var parts = value.split('/'), path = [];
        for (var i = 0; i < parts.length; ++i) {
            if (parts[i].length === 0 || parts[i] === '.') continue;
            if (parts[i] === '..') {
                if (!path.length) return null;
                path.pop();
            } else path.push(parts[i]);
        }
        return path.join('/');
    }
    try { FS.mkdir(base); } catch (_) {}
    Object.keys(files).forEach(function(name) {
        var key = normalize(name), source = files[name];
        if (!key || typeof source !== 'string' || source.indexOf('\u0000') >= 0) return;
        var target = base + '/' + key, slash = target.lastIndexOf('/');
        if (slash > base.length) { try { FS.mkdirTree(target.slice(0, slash)); } catch (_) {} }
        try { FS.writeFile(target, source, {encoding: 'utf8'}); } catch (_) {}
    });
    var api = Module['eshkolGuestFilesystem'];
    if (api && typeof api === 'object') {
        if (!Array.isArray(api.workspaces)) api.workspaces = [];
        api.workspaces.push(base);
    }
    if (!Array.isArray(Module['eshkolGuestWorkspaces'])) Module['eshkolGuestWorkspaces'] = [];
    Module['eshkolGuestWorkspaces'].push(base);
    return 1;
});
#endif

static const VmHostPolicy vm_host_wasm_policy = {0, NULL};
#if defined(__EMSCRIPTEN__)
static unsigned vm_guest_workspace_serial = 0;
#endif

static VmGuestFilesystem *vm_guest_workspace(const VmHostPolicy *policy) {
    return policy ? (VmGuestFilesystem *)policy->opaque : NULL;
}

static VmHostResult vm_host_wasm_authorize(const VmHostPolicy *policy,
                                            VmHostCapability capability) {
    VmGuestFilesystem *workspace = vm_guest_workspace(policy);
    if (!policy || !workspace || !workspace->enabled ||
        !(policy->ceiling & (unsigned)capability))
        return vm_host_refusal(capability);
    return vm_host_result(VM_HOST_OK);
}

#if defined(__EMSCRIPTEN__)
/* Resolve only within the VM's MEMFS root.  Traversal is rejected before any
 * libc filesystem call; absolute guest paths are root-relative. */
static int vm_guest_resolve(const VmHostPolicy *policy, const char *path,
                            char *out, size_t capacity) {
    VmGuestFilesystem *workspace = vm_guest_workspace(policy);
    if (!workspace || !workspace->enabled || !path || !*path) return 0;
    char relative[1024];
    relative[0] = '\0';
    char *parts[128];
    size_t used = 0;
    int depth = 0;
    const char *cursor = path;
    while (*cursor) {
        while (*cursor == '/') ++cursor;
        if (!*cursor) break;
        const char *end = strchr(cursor, '/');
        size_t length = end ? (size_t)(end - cursor) : strlen(cursor);
        if (length == 1 && cursor[0] == '.') {
            /* no-op */
        } else if (length == 2 && cursor[0] == '.' && cursor[1] == '.') {
            if (depth == 0) return 0;
            used = (size_t)(parts[--depth] - relative);
            if (used) --used;
            relative[used] = '\0';
        } else {
            if (!length || length >= sizeof(relative) - used || depth >= 128) return 0;
            if (used) relative[used++] = '/';
            parts[depth++] = relative + used;
            memcpy(relative + used, cursor, length);
            used += length;
            relative[used] = '\0';
        }
        cursor = end ? end + 1 : cursor + length;
    }
    int written = snprintf(out, capacity, "%s/%s", workspace->root, relative);
    return written >= 0 && (size_t)written < capacity;
}

int vm_guest_filesystem_init(VmHostPolicy *policy, VmGuestFilesystem *workspace) {
    if (!policy || !workspace) return 0;
    memset(workspace, 0, sizeof(*workspace));
    policy->opaque = workspace;
    if (!vm_guest_fs_enabled()) return 1;
    unsigned serial = ++vm_guest_workspace_serial;
    if (!serial || snprintf(workspace->root, sizeof(workspace->root),
                            "/eshkol-guest-%u", serial) < 0)
        return 0;
    workspace->enabled = vm_guest_fs_sync(workspace->root);
    if (workspace->enabled)
        policy->ceiling = VM_HOST_FILE_READ | VM_HOST_FILE_WRITE;
    return 1;
}
#else
int vm_guest_filesystem_init(VmHostPolicy *policy, VmGuestFilesystem *workspace) {
    if (policy) { policy->opaque = workspace; policy->ceiling = 0; }
    if (workspace) memset(workspace, 0, sizeof(*workspace));
    return 1;
}
#endif

void vm_guest_filesystem_dispose(VmHostPolicy *policy, VmGuestFilesystem *workspace) {
    /* Keep the root so browser callers can inspect guest-created files. */
    if (policy) policy->opaque = NULL;
    if (workspace) workspace->enabled = 0;
}

static VmHostResult vm_host_wasm_open(const VmHostPolicy *policy, const char *path,
                                     VmHostOpenMode mode, FILE **out) {
    if (out) *out = NULL;
    VmHostResult result = vm_host_wasm_authorize(policy, vm_host_open_capability(mode));
    if (result.code != VM_HOST_OK) return result;
#if defined(__EMSCRIPTEN__)
    char resolved[1200];
    if (!out || !vm_guest_resolve(policy, path, resolved, sizeof(resolved)))
        return vm_host_result(VM_HOST_ERR_INVALID);
    static const char *const modes[] = {"rb", "wb", "ab"};
    *out = fopen(resolved, modes[mode]);
    return vm_host_result(*out ? VM_HOST_OK : VM_HOST_ERR_IO);
#else
    (void)path; (void)mode;
    return vm_host_result(VM_HOST_ERR_CAPABILITY_DENIED);
#endif
}

static VmHostResult vm_host_wasm_path(const VmHostPolicy *policy, const char *path,
                                     VmHostPathOp op, int *out) {
    if (out) *out = 0;
    VmHostResult result = vm_host_wasm_authorize(policy, vm_host_path_capability(op));
    if (result.code != VM_HOST_OK) return result;
#if defined(__EMSCRIPTEN__)
    char resolved[1200];
    if (!out || !vm_guest_resolve(policy, path, resolved, sizeof(resolved)))
        return vm_host_result(VM_HOST_ERR_INVALID);
    struct stat info;
    switch (op) {
    case VM_HOST_PATH_READABLE: *out = access(resolved, R_OK) == 0; break;
    case VM_HOST_PATH_WRITABLE: *out = access(resolved, W_OK) == 0; break;
    case VM_HOST_PATH_EXISTS: *out = access(resolved, F_OK) == 0; break;
    case VM_HOST_PATH_DIRECTORY:
        *out = stat(resolved, &info) == 0 && S_ISDIR(info.st_mode); break;
    case VM_HOST_PATH_MKDIR: *out = mkdir(resolved, 0755) == 0; break;
    case VM_HOST_PATH_RMDIR: *out = rmdir(resolved) == 0; break;
    case VM_HOST_PATH_DELETE: *out = remove(resolved) == 0; break;
    default: return vm_host_result(VM_HOST_ERR_INVALID);
    }
    return vm_host_result(VM_HOST_OK);
#else
    (void)path; (void)op;
    return vm_host_result(VM_HOST_ERR_CAPABILITY_DENIED);
#endif
}

static VmHostResult vm_host_wasm_list(const VmHostPolicy *policy, const char *path,
                                     VmHostVisitName visit, void *context) {
    VmHostResult result = vm_host_wasm_authorize(policy, VM_HOST_FILE_READ);
    if (result.code != VM_HOST_OK) return result;
#if defined(__EMSCRIPTEN__)
    char resolved[1200];
    if (!visit || !vm_guest_resolve(policy, path, resolved, sizeof(resolved)))
        return vm_host_result(VM_HOST_ERR_INVALID);
    DIR *dir = opendir(resolved);
    if (!dir) return vm_host_result(VM_HOST_ERR_IO);
    int complete = 1;
    for (;;) {
        errno = 0;
        struct dirent *entry = readdir(dir);
        if (!entry) { complete = errno == 0; break; }
        if (!visit(context, entry->d_name, strlen(entry->d_name))) { complete = 0; break; }
    }
    if (closedir(dir) != 0) complete = 0;
    return vm_host_result(complete ? VM_HOST_OK : VM_HOST_ERR_IO);
#else
    (void)path; (void)visit; (void)context;
    return vm_host_result(VM_HOST_ERR_CAPABILITY_DENIED);
#endif
}

static VmHostResult vm_host_wasm_export(const VmHostPolicy *policy, const char *path,
                                       const int64_t *shape, int rank,
                                       const double *data, int64_t count) {
    VmHostResult result = vm_host_wasm_authorize(policy, VM_HOST_FILE_WRITE);
    if (result.code != VM_HOST_OK) return result;
#if defined(__EMSCRIPTEN__)
    char resolved[1200];
    if (!shape || rank <= 0 || !data || count <= 0 ||
        !vm_guest_resolve(policy, path, resolved, sizeof(resolved)))
        return vm_host_result(VM_HOST_ERR_INVALID);
    FILE *file = fopen(resolved, "wb");
    if (!file) return vm_host_result(VM_HOST_ERR_IO);
    int ok = fprintf(file, "# eshkol tensor rank %d\n", rank) >= 0;
    for (int i = 0; ok && i < rank; ++i)
        ok = fprintf(file, "%s%lld", i ? " " : "", (long long)shape[i]) >= 0;
    if (ok) ok = fputc('\n', file) != EOF;
    for (int64_t i = 0; ok && i < count; ++i)
        ok = fprintf(file, "%.17g%s", data[i], (i + 1 == count) ? "\n" : " ") >= 0;
    if (fclose(file) != 0) ok = 0;
    return vm_host_result(ok ? VM_HOST_OK : VM_HOST_ERR_IO);
#else
    (void)path; (void)shape; (void)rank; (void)data; (void)count;
    return vm_host_result(VM_HOST_ERR_CAPABILITY_DENIED);
#endif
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
