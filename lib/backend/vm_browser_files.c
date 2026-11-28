/* Product browser projects supply UTF-8 source in the VM instance's virtual
 * file map. Resolving a name here never opens a host file or performs a fetch. */
#if defined(__EMSCRIPTEN__) && defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
#include <emscripten.h>
EM_JS(char*, vm_guest_source_at, (const char* requested, const char* including,
                               char* canonical, size_t capacity, int root_fallback), {
    var files = Module['eshkolFiles'];
    if (!files) return 0;
    var name = UTF8ToString(requested);
    var parent = including ? UTF8ToString(including) : '';
    var slash = parent.lastIndexOf('/');
    var directory = slash >= 0 ? parent.slice(0, slash + 1) : '';
    function normalize(value) {
        var parts = value.split('/'), path = [];
        for (var i = 0; i < parts.length; ++i) {
            if (parts[i] === '' || parts[i] === '.') continue;
            if (parts[i] === '..') {
                if (!path.length) return null;
                path.pop();
            } else {
                path.push(parts[i]);
            }
        }
        return path.join('/');
    }
    var candidates = name.charAt(0) === '/' ? [name] : [directory + name];
    if (root_fallback && directory) candidates.push(name);
    for (var i = 0; i < candidates.length; ++i) {
        var key = normalize(candidates[i]);
        if (!key || !Object.prototype.hasOwnProperty.call(files, key)) continue;
        var source = files[key];
        if (typeof source !== 'string' || source.indexOf('\u0000') >= 0 ||
            lengthBytesUTF8(key) >= capacity) return 0;
        stringToUTF8(key, canonical, capacity);
        return stringToNewUTF8(source);
    }
    return 0;
});
#elif defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
static char* vm_guest_source_at(const char* requested, const char* including,
                             char* canonical, size_t capacity, int root_fallback) {
    (void)requested; (void)including; (void)canonical; (void)capacity; (void)root_fallback;
    return NULL;
}
#endif

#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
static char* vm_guest_source(const char* name, const char* including, char* path, size_t capacity) {
    return vm_guest_source_at(name, including, path, capacity, 1);
}

typedef struct {
    const char* including;
    char* path;
    size_t capacity;
    char* source;
} VmGuestModuleSearch;

static int vm_find_guest_module_candidate(const char* candidate, void* context) {
    VmGuestModuleSearch* search = (VmGuestModuleSearch*)context;
    search->source = vm_guest_source_at(candidate, search->including, search->path, search->capacity, 0);
    return search->source != NULL;
}

static char* vm_guest_module_source(const char* name, const char* including, char* path, size_t capacity) {
    VmGuestModuleSearch search = {including, path, capacity, NULL};
    if (!eshkol_visit_module_candidates(name, vm_find_guest_module_candidate, &search) &&
        including && strchr(including, '/')) {
        search.including = NULL;
        eshkol_visit_module_candidates(name, vm_find_guest_module_candidate, &search);
    }
    return search.source;
}
#endif
