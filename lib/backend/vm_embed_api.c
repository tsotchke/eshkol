/* ADR-0064 embedding boundary. Include once before the unity implementation
 * with ESHKOL_VM_EMBED_PRELUDE set, then once after the REPL and ESKB helpers. */

#ifdef ESHKOL_VM_EMBED_PRELUDE

#include <stdarg.h>

enum { VM_EMBED_ALLOC_BUCKETS = 256 };
typedef struct VmEmbedAllocation {
    struct VmEmbedAllocation* next;
    void* ptr;
    size_t bytes;
} VmEmbedAllocation;

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} VmEmbedOutput;

struct EshkolVmInstance {
    VM* legacy_handle_discriminator; /* NULL, unlike a loaded ESKB handle. */
    void* session;
    eshkol_vm_host_native_fn* natives;
    size_t native_count;
    size_t max_steps;
    size_t steps_left;
    size_t sdnc_limit;
    size_t sdnc_remaining;
    size_t memory_budget;
    size_t allocated;
    VmEmbedAllocation* allocations[VM_EMBED_ALLOC_BUCKETS];
    VmEmbedOutput output[2];
    const char* failure;
    int executing;
    char last_error[512];
};

static ESHKOL_RUNTIME_THREAD_LOCAL EshkolVmInstance* vm_embed_active;

static size_t vm_embed_hash(const void* p) {
    return ((uintptr_t)p >> 4) % VM_EMBED_ALLOC_BUCKETS;
}

static VmEmbedAllocation** vm_embed_find(EshkolVmInstance* inst, const void* p) {
    VmEmbedAllocation** link = &inst->allocations[vm_embed_hash(p)];
    while (*link && (*link)->ptr != p) link = &(*link)->next;
    return link;
}

static void vm_embed_uncharge(EshkolVmInstance* inst, const void* p) {
    VmEmbedAllocation** link = vm_embed_find(inst, p);
    if (!*link) return;
    VmEmbedAllocation* allocation = *link;
    *link = allocation->next;
    inst->allocated -= allocation->bytes + sizeof(*allocation);
    free(allocation);
}

static int vm_embed_room(EshkolVmInstance* inst, size_t old, size_t bytes) {
    if (bytes <= inst->memory_budget - (inst->allocated - old)) return 1;
    if (!inst->failure) inst->failure = "VM memory budget exceeded";
    return 0;
}

static void* vm_embed_realloc(void* p, size_t bytes) {
    EshkolVmInstance* inst = vm_embed_active;
    if (!inst) return realloc(p, bytes);
    if (!bytes) {
        vm_embed_uncharge(inst, p);
        free(p);
        return NULL;
    }
    VmEmbedAllocation** prior = vm_embed_find(inst, p);
    VmEmbedAllocation* entry = *prior;
    size_t old = entry ? entry->bytes + sizeof(*entry) : 0;
    if (bytes > SIZE_MAX - sizeof(*entry) ||
        !vm_embed_room(inst, old, bytes + sizeof(*entry))) {
        if (!inst->failure) inst->failure = "VM memory budget exceeded";
        return NULL;
    }
    VmEmbedAllocation* record = entry ? entry : malloc(sizeof(*record));
    if (!record) return NULL;
    void* fresh = realloc(p, bytes);
    if (!fresh) { if (!entry) free(record); return NULL; }
    if (entry) *prior = entry->next;
    size_t bucket = vm_embed_hash(fresh);
    record->ptr = fresh;
    record->bytes = bytes;
    record->next = inst->allocations[bucket];
    inst->allocations[bucket] = record;
    inst->allocated = inst->allocated - old + bytes + sizeof(*record);
    return fresh;
}

static void* vm_embed_malloc(size_t bytes) {
    return vm_embed_realloc(NULL, bytes ? bytes : 1);
}

static void* vm_embed_calloc(size_t count, size_t bytes) {
    if (bytes && count > SIZE_MAX / bytes) return NULL;
    size_t size = count * bytes;
    void* p = vm_embed_malloc(size);
    if (p) memset(p, 0, size);
    return p;
}

static void vm_embed_free(void* p) {
    if (vm_embed_active && p) vm_embed_uncharge(vm_embed_active, p);
    free(p);
}

static char* vm_embed_strndup(const char* s, size_t max) {
    size_t len = 0;
    while (len < max && s[len]) ++len;
    if (len == SIZE_MAX) return NULL;
    char* copy = vm_embed_malloc(len + 1);
    if (copy) { memcpy(copy, s, len); copy[len] = 0; }
    return copy;
}

static char* vm_embed_strdup(const char* s) {
    return vm_embed_strndup(s, SIZE_MAX);
}

static VmEmbedOutput* vm_embed_stream(FILE* file) {
    if (!vm_embed_active) return NULL;
    if (file == stdout) return &vm_embed_active->output[0];
    if (file == stderr) return &vm_embed_active->output[1];
    return NULL;
}

static int vm_embed_output_room(VmEmbedOutput* out, size_t len) {
    if (len >= SIZE_MAX - out->len) return 0;
    size_t need = out->len + len + 1;
    if (need <= out->cap) return 1;
    size_t cap = out->cap && out->cap <= SIZE_MAX / 2 ? out->cap * 2 : 128;
    if (cap < need || cap > vm_embed_active->memory_budget - vm_embed_active->allocated)
        cap = need;
    char* data = vm_embed_realloc(out->data, cap);
    if (!data) {
        if (!vm_embed_active->failure) vm_embed_active->failure = "VM output capture failed";
        return 0;
    }
    out->data = data;
    out->cap = cap;
    return 1;
}

static size_t vm_embed_fwrite(const void* data, size_t size, size_t n, FILE* file) {
    VmEmbedOutput* out = vm_embed_stream(file);
    if (!out) return fwrite(data, size, n, file);
    if (!size || !n) return 0;
    if (n > SIZE_MAX / size || !vm_embed_output_room(out, n * size)) return 0;
    memcpy(out->data + out->len, data, n * size);
    out->len += n * size;
    out->data[out->len] = 0;
    return n;
}

static int vm_embed_vfprintf(FILE* file, const char* format, va_list ap) {
    VmEmbedOutput* out = vm_embed_stream(file);
    if (!out) return vfprintf(file, format, ap);
    va_list copy;
    va_copy(copy, ap);
    int n = vsnprintf(NULL, 0, format, copy);
    va_end(copy);
    if (n < 0 || !vm_embed_output_room(out, (size_t)n)) return -1;
    int result = vsnprintf(out->data + out->len, out->cap - out->len, format, ap);
    if (result == n) out->len += (size_t)n;
    return result;
}

static int vm_embed_fprintf(FILE* file, const char* format, ...) {
    va_list ap;
    va_start(ap, format);
    int result = vm_embed_vfprintf(file, format, ap);
    va_end(ap);
    return result;
}

static int vm_embed_printf(const char* format, ...) {
    va_list ap;
    va_start(ap, format);
    int result = vm_embed_vfprintf(stdout, format, ap);
    va_end(ap);
    return result;
}

static int vm_embed_fputs(const char* s, FILE* file) {
    size_t len = strlen(s);
    return vm_embed_fwrite(s, 1, len, file) == len ? 0 : EOF;
}

static int vm_embed_fputc(int c, FILE* file) {
    unsigned char byte = (unsigned char)c;
    return vm_embed_fwrite(&byte, 1, 1, file) == 1 ? byte : EOF;
}

static int vm_embed_puts(const char* s) {
    return vm_embed_fputs(s, stdout) < 0 ? EOF : vm_embed_fputc('\n', stdout);
}

static int vm_embed_putchar(int c) { return vm_embed_fputc(c, stdout); }

static int vm_embed_native_gate(VM* vm, int fid);
static int vm_embed_step(VM* vm);
static int vm_embed_charge_sdnc(VM* vm, size_t units);

#define malloc vm_embed_malloc
#define calloc vm_embed_calloc
#define realloc vm_embed_realloc
#define free vm_embed_free
#define strdup vm_embed_strdup
#define strndup vm_embed_strndup
#define fwrite vm_embed_fwrite
#define fprintf vm_embed_fprintf
#define vfprintf vm_embed_vfprintf
#define printf vm_embed_printf
#define fputs vm_embed_fputs
#define fputc vm_embed_fputc
#define puts vm_embed_puts
#undef putchar
#define putchar vm_embed_putchar

#else

/* The desktop table is shared with the CLI. An embedder receives just the
 * deterministic language primitives here and the explicitly supplied slots. */
static int vm_embed_pure_native(int fid) {
    if (ESHKOL_VM_IS_PACKED_LITERAL_FID(fid) ||
        (fid >= 20 && fid <= 35) || (fid >= 200 && fid <= 239) ||
        (fid >= 370 && fid <= 393) || (fid >= 750 && fid <= 758) ||
        fid == 1840 || fid == 1849 || (fid >= 2820 && fid <= 2839))
        return 1;
    switch (fid) {
    case 60: case 61: case 62: case 69: case 70: case 71: case 72:
    case 73: case 74: case 75: case 76: case 77: case 78:
    case 133: case 134: case VM_NATIVE_OBJECT_IDENTITY:
    case 100: case 101: case 151: case 252:
    case 351: case 365: case 393:
    case 586: case 587: case 590: case 591: case 592:
    case 596: case 597: case 598: case 618:
    case 1713: case 1714:
    case 2226: case VM_NATIVE_ERROR_WITH_IRRITANTS: case VM_NATIVE_APPLY_PACKED:
    case VM_NATIVE_REVERSE_FRESH_LIST: case VM_NATIVE_LATE_GLOBAL_READ:
        return 1;
    default:
        return 0;
    }
}

/* SDNC calls are opt-in, local to this instance, and independently metered.
 * The ordinary interpreter uses the same kernels without an embedder budget. */
static int vm_embed_charge_sdnc(VM* vm, size_t units) {
    EshkolVmInstance* inst = vm_embed_active;
    if (!inst || !inst->executing) return 1;
    if (units > inst->sdnc_remaining) {
        inst->failure = "VM SDNC work limit exceeded";
        vm->error = 1;
        return 0;
    }
    inst->sdnc_remaining -= units;
    return 1;
}

/* A return of one means the gate handled or refused this call. */
static int vm_embed_native_gate(VM* vm, int fid) {
    EshkolVmInstance* inst = vm_embed_active;
    if (!inst || !inst->executing || vm_embed_pure_native(fid)) return 0;
    if (inst->sdnc_limit && fid >= VM_SDNC_PROGRAM && fid <= VM_SDNC_IMPROVE)
        return !vm_embed_charge_sdnc(vm, 1);
    if (inst->native_count == 0 || fid < ESHKOL_VM_HOST_NATIVE_BASE) {
        inst->failure = "VM host operation denied";
        fprintf(stderr, "%s (native ID %d)\n", inst->failure, fid);
        vm->error = 1;
        return 1;
    }
    if (fid >= ESHKOL_VM_HOST_NATIVE_BASE) {
        size_t slot = (size_t)(fid - ESHKOL_VM_HOST_NATIVE_BASE);
        if (slot < inst->native_count && inst->natives[slot]) {
            if (inst->natives[slot](vm) != 0) {
                inst->failure = "VM host callback failed";
                vm->error = 1;
            }
            return 1;
        }
    }
    inst->failure = "VM host operation denied";
    fprintf(stderr, "%s (native ID %d)\n", inst->failure, fid);
    vm->error = 1;
    return 1;
}

static int vm_embed_step(VM* vm) {
    EshkolVmInstance* inst = vm_embed_active;
    if (!inst || !inst->executing) return 1;
    if (!inst->failure && inst->steps_left) {
        --inst->steps_left;
        return 1;
    }
    if (!inst->failure) inst->failure = "VM step limit exceeded";
    vm->error = 1;
    return 0;
}

static void vm_embed_clear_output(EshkolVmInstance* inst) {
    for (int i = 0; i < 2; ++i) {
        free(inst->output[i].data);
        inst->output[i] = (VmEmbedOutput){0};
    }
}

static int vm_embed_begin(EshkolVmInstance* inst) {
    if (!inst || vm_embed_active) return -1;
    vm_embed_active = inst;
    inst->last_error[0] = 0;
    inst->failure = NULL;
    inst->steps_left = inst->max_steps;
    inst->sdnc_remaining = inst->sdnc_limit;
    return 0;
}

static int vm_embed_finish(EshkolVmInstance* inst, int status, const char* fallback,
                           char** out, char** err) {
    if (inst->failure) status = -1;
    if (status) {
        const char* message = inst->failure ? inst->failure : inst->output[1].data;
        snprintf(inst->last_error, sizeof(inst->last_error), "%s",
                 message && *message ? message : fallback);
    }
    char** results[] = {out, err};
    for (int i = 0; i < 2; ++i) {
        if (!results[i]) continue;
        char* data = inst->output[i].data;
        if (!data) data = vm_embed_malloc(1);
        if (data) {
            data[inst->output[i].len] = 0;
            vm_embed_uncharge(inst, data);
            *results[i] = data;
            inst->output[i] = (VmEmbedOutput){0};
        } else {
            snprintf(inst->last_error, sizeof(inst->last_error), "VM output capture failed");
            status = -1;
        }
    }
    vm_embed_clear_output(inst);
    inst->executing = 0;
    vm_embed_active = NULL;
    return status ? -1 : 0;
}

static void vm_embed_release_instance(EshkolVmInstance* inst) {
    repl_session_destroy(inst->session);
    inst->session = NULL;
    /* The compiler's macro registry is process-wide, but its entries were
     * charged to this instance and the bulk teardown below reclaims them.
     * Forget them here (without freeing) so the next instance cannot read
     * storage this one returned. */
    vm_macro_forget_all();
    free(inst->natives);
    vm_embed_clear_output(inst);
    /* Only compiler scratch allocations may remain after full teardown. */
    for (int i = 0; i < VM_EMBED_ALLOC_BUCKETS; ++i)
        while (inst->allocations[i]) free(inst->allocations[i]->ptr);
    vm_embed_active = NULL;
    free(inst);
}

_Static_assert(sizeof(EshkolVmConfig) >= sizeof(void*) + 2 * sizeof(size_t) + sizeof(int),
               "EshkolVmConfig layout changed — bump ESHKOL_VM_ABI_VERSION");

uint32_t eshkol_vm_abi_version(void) { return ESHKOL_VM_ABI_VERSION; }

EshkolVmInstance* eshkol_vm_create(const EshkolVmConfig* cfg) {
    if (vm_embed_active) return NULL;
    size_t limit = cfg && cfg->memory_budget_bytes
        ? cfg->memory_budget_bytes : (size_t)64 * 1024 * 1024;
    if (limit < sizeof(EshkolVmInstance)) return NULL;
    EshkolVmInstance* inst = calloc(1, sizeof(*inst));
    if (!inst) return NULL;
    inst->allocated = sizeof(*inst);
    inst->memory_budget = limit;
    inst->max_steps = cfg && cfg->max_steps ? cfg->max_steps : 1000000;
    vm_embed_active = inst;

    const EshkolVmHostNatives* ops = cfg && !cfg->fail_closed_host
        ? (const EshkolVmHostNatives*)cfg->host_ops : NULL;
    if (ops && ops->native_count) {
        if (!ops->natives || ops->native_count > (size_t)eshkol_vm_host_native_capacity())
            goto fail;
        inst->natives = calloc(ops->native_count, sizeof(*inst->natives));
        if (!inst->natives) goto fail;
        for (size_t i = 0; i < ops->native_count; ++i) {
            if (!ops->natives[i].fn) goto fail;
            inst->natives[i] = ops->natives[i].fn;
        }
        inst->native_count = ops->native_count;
    }

    inst->session = repl_session_create();
    if (!inst->session || inst->failure) goto fail;
    vm_embed_clear_output(inst);
    vm_embed_active = NULL;
    return inst;
fail:
    vm_embed_release_instance(inst);
    return NULL;
}

void eshkol_vm_destroy(EshkolVmInstance* inst) {
    if (!inst || vm_embed_active) return;
    VM* legacy;
    memcpy(&legacy, inst, sizeof(legacy));
    if (legacy) {
        eshkol_vm_release_chunk((EshkolVmHandle*)(void*)inst);
        return;
    }
    vm_embed_active = inst;
    vm_embed_release_instance(inst);
}

void eshkol_vm_free_buffer(char* buf) { free(buf); }

const char* eshkol_vm_last_error(const EshkolVmInstance* inst) {
    return inst ? inst->last_error : "VM instance is required";
}

int eshkol_vm_set_sdnc_work_limit(EshkolVmInstance* inst, size_t units) {
    if (!inst || vm_embed_active) return -1;
    inst->sdnc_limit = units;
    return 0;
}

int eshkol_vm_reset(EshkolVmInstance* inst) {
    if (vm_embed_begin(inst)) return -1;
    repl_session_destroy(inst->session);
    inst->session = repl_session_create();
    if (inst->failure && inst->session) {
        repl_session_destroy(inst->session);
        inst->session = NULL;
    }
    return vm_embed_finish(inst, inst->session ? 0 : -1,
                           "VM reset failed", NULL, NULL);
}

static int vm_embed_begin_eval(EshkolVmInstance* inst, char** out, char** err) {
    if (out) *out = NULL;
    if (err) *err = NULL;
    if (vm_embed_begin(inst)) return -1;
    if (out && out == err)
        return vm_embed_finish(inst, -1, "VM output locations must be distinct", NULL, NULL);
    inst->executing = 1;
    return 0;
}

int eshkol_vm_eval_source(EshkolVmInstance* inst, const char* source,
                          char** out, char** err) {
    if (vm_embed_begin_eval(inst, out, err)) return -1;
    ReplSession* rs = inst->session;
    int status = -1;
    if (source && rs) {
        size_t len = 0;
        while (len < inst->memory_budget && source[len]) ++len;
        if (len == inst->memory_budget) inst->failure = "VM source exceeds the memory budget";
        else if (!vm_reject_type_violations(source, NULL))
            status = repl_session_eval(rs, source, 0);
    }
    return vm_embed_finish(inst, status, "VM source evaluation failed", out, err);
}

int eshkol_vm_eval_eskb(EshkolVmInstance* inst, const uint8_t* bytes, size_t len,
                        char** out, char** err) {
    if (vm_embed_begin_eval(inst, out, err)) return -1;
    int status = -1;
    if (len > inst->memory_budget) inst->failure = "ESKB input exceeds the memory budget";
    if (!inst->failure && bytes && len) {
        EshkolVmHandle* h = eshkol_vm_load_chunk(bytes, len);
        if (h) {
            status = eshkol_vm_run(h);
            eshkol_vm_release_chunk(h);
        }
    }
    return vm_embed_finish(inst, status, "VM could not execute the ESKB input", out, err);
}

#endif
