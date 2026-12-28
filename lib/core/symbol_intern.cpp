/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Symbol interning — process-global canonical symbol table with its
 * own process-lifetime backing store (NOT the global arena).
 *
 * Why a dedicated backing store:
 *   Symbols are process-lifetime by design — R7RS §6.5 requires eq?
 *   on symbol literals to hold across every module in the same image,
 *   so the canonical pointer must survive as long as any code that
 *   could reference it. The obvious backing store is the main
 *   arena, but the main arena gets reset during runtime lifecycle
 *   events (REPL restart, test-batch boundary, Python binding
 *   destroy) and between embedded instances — every reset dangles
 *   every interned symbol's char buffer. Storing them here, in a
 *   per-page malloc'd pool breaks that coupling: symbol pointers stay
 *   valid regardless of arena lifecycle, and dual-instance embedding
 *   becomes safe. The table is cleared only at process exit so leak
 *   checkers do not report intentional process-lifetime storage.
 *
 *   Each symbol needs an 8-byte ESHKOL_OBJECT_HEADER immediately
 *   preceding its char data so ESHKOL_GET_HEADER(ptr) at runtime
 *   reads HEAP_SUBTYPE_SYMBOL (not whatever happens to live there).
 *   We allocate (header + chars + NUL) as one block and return
 *   a pointer past the header, matching the invariant the runtime
 *   relies on.
 *
 * This TU also lives in eshkol-static so codegen-emitted calls to
 * eshkol_intern_symbol_lookup (symbol literals in compiled stdlib.o)
 * don't drag introspection.cpp.o into user binaries. All runtime
 * helpers that need interning — string->symbol, procedure-name,
 * type-of — route through the single shared table here.
 */

#include <eshkol/eshkol.h>
#include <eshkol/core/object_limits.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>

namespace {

struct InternedEntry {
    char* symbol_ptr;  /* points past the header to the NUL-terminated data */
};

std::mutex g_symbol_mutex;
std::unordered_map<std::string, InternedEntry> g_interned_symbols;

/*
 * Allocate `len+1` bytes for a symbol's character data, preceded by
 * an 8-byte ESHKOL_OBJECT_HEADER with subtype=HEAP_SUBTYPE_SYMBOL.
 * Returns a pointer to the char data (header sits at ptr-8).
 *
 * Backed by plain malloc because symbols are process-lifetime. An
 * arena's bulk-reset is not helpful here and is actively harmful.
 * Small per-symbol overhead (~40 bytes including malloc bookkeeping)
 * times ~10k symbols in a large process is ~400 KB.
 */
char* alloc_symbol_block(const char* src, size_t len) {
    if (len > ESHKOL_OBJECT_MAX_PAYLOAD_BYTES - 1 ||
        len > SIZE_MAX - ESHKOL_OBJECT_HEADER_SIZE - 1) {
        return nullptr;
    }
    size_t header_sz = ESHKOL_OBJECT_HEADER_SIZE;
    size_t total = header_sz + len + 1;
    uint8_t* block = static_cast<uint8_t*>(std::malloc(total));
    if (!block) return nullptr;
    eshkol_stamp_object_header(block, HEAP_SUBTYPE_SYMBOL, 0, static_cast<uint32_t>(len + 1));
    char* data = reinterpret_cast<char*>(block + header_sz);
    std::memcpy(data, src, len);
    data[len] = '\0';
    return data;
}

/** Free a symbol's char block previously returned by alloc_symbol_block,
 *  accounting for the header offset. No-op if `symbol_ptr` is NULL. */
void free_symbol_block(char* symbol_ptr) {
    if (!symbol_ptr) return;
    std::free(reinterpret_cast<uint8_t*>(symbol_ptr) -
              ESHKOL_OBJECT_HEADER_SIZE);
}

/** Free every interned symbol's backing block and clear the table.
 *  Registered via std::atexit so it runs once at process exit. */
void cleanup_symbol_table() {
    std::lock_guard<std::mutex> lock(g_symbol_mutex);
    for (auto& item : g_interned_symbols) {
        free_symbol_block(item.second.symbol_ptr);
    }
    g_interned_symbols.clear();
}

const bool g_cleanup_registered = [] {
    std::atexit(cleanup_symbol_table);
    return true;
}();

} /* anonymous namespace */

/*
 * Return the canonical char* pointer for a symbol spelled `name`.
 * The pointer refers to a NUL-terminated string with the SYMBOL
 * header at ptr-8 (so ESHKOL_GET_HEADER works). Every distinct
 * spelling maps to exactly one pointer so eq? on symbol literals
 * across modules is pointer equality (R7RS §6.5).
 *
 * Codegen emits `call` to this function for every symbol literal
 * and every user-facing interning path (string->symbol,
 * procedure-name, type-of) routes through it too, so runtime and
 * compile-time interning stay unified.
 *
 * Thread-safe. Returns nullptr on allocation failure or if `name`
 * is NULL.
 */
extern "C" void* eshkol_intern_symbol_lookup(const char* name) {
    if (!name) return nullptr;

    std::string key(name);

    /* Fast path: already interned. */
    {
        std::lock_guard<std::mutex> lock(g_symbol_mutex);
        auto it = g_interned_symbols.find(key);
        if (it != g_interned_symbols.end()) {
            return it->second.symbol_ptr;
        }
    }

    /* Allocate outside the lock — malloc is fast but we still don't
     * want to hold the interning lock across it. */
    char* sym_str = alloc_symbol_block(name, key.size());
    if (!sym_str) return nullptr;

    /* Insert. Re-check in case another thread won the race — if so,
     * free our speculative allocation so the canonical pointer
     * stays singular. */
    {
        std::lock_guard<std::mutex> lock(g_symbol_mutex);
        auto it = g_interned_symbols.find(key);
        if (it != g_interned_symbols.end()) {
            free_symbol_block(sym_str);
            return it->second.symbol_ptr;
        }
        g_interned_symbols[key] = {sym_str};
    }
    return sym_str;
}

extern "C" uint64_t eshkol_make_logic_var(const char* name);

extern "C" void eshkol_string_to_symbol_cstr_out(const char* str_value, eshkol_tagged_value_t* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (str_value && str_value[0] == '?' && str_value[1] != '\0') {
        out->type = ESHKOL_VALUE_LOGIC_VAR;
        out->data.int_val = static_cast<int64_t>(eshkol_make_logic_var(str_value));
        return;
    }
    void* sym = eshkol_intern_symbol_lookup(str_value);
    if (!sym) {
        out->type = ESHKOL_VALUE_NULL;
        return;
    }
    out->type = ESHKOL_VALUE_HEAP_PTR;
    out->data.ptr_val = reinterpret_cast<uint64_t>(sym);
}
