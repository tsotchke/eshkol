/* Product browser projects supply UTF-8 source in the VM instance's virtual
 * file map. Resolving a name here never opens a host file or performs a fetch. */
#if defined(__EMSCRIPTEN__) && defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
#include <emscripten.h>
EM_JS(char*, vm_guest_source, (const char* requested, const char* including,
                               char* canonical, size_t capacity), {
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
    var candidates = name.charAt(0) === '/' ? [name] : [directory + name, name];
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
static char* vm_guest_source(const char* requested, const char* including,
                             char* canonical, size_t capacity) {
    (void)requested; (void)including; (void)canonical; (void)capacity;
    return NULL;
}
#endif
