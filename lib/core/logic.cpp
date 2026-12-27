/*
 * Logic Engine Implementation for Eshkol Consciousness Engine
 *
 * Implements: logic variables, substitutions, unification, knowledge base.
 * All allocations use arena_allocate_with_header (bignum pattern).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/logic.h>
#include <eshkol/eshkol.h>
#include <eshkol/logger.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <atomic>
#include <deque>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

/* eshkol_fprint_double (R7RS flonum external representation +inf.0/-inf.0/
 * +nan.0) is declared in <eshkol/eshkol.h>, included above. */

/* ===== Logic Variable Registry (Dynamic, Unbounded, O(1) Lookup) ===== */

/* Global variable name registry. Thread-safe via mutex (protects the dynamic
 * vector and hash index) and atomic counter (g_var_count). Strings live in a
 * pointer-stable deque so names are never truncated and existing C-string
 * pointers remain valid across growth. */
static std::vector<const char*> g_var_names;
static std::unordered_map<std::string_view, uint64_t> g_var_name_to_id;
static std::deque<std::string> g_var_name_storage;
static std::atomic<uint64_t> g_var_count{0};
static std::mutex g_var_mutex;

/* ═══════════════════════════════════════════════════════════════════
 * Predicate Interning — dynamic unbounded hash-interned table so
 * pointer equality works in unification without fixed pool limits.
 * ═══════════════════════════════════════════════════════════════════ */
static std::unordered_map<std::string_view, const char*> g_pred_table;
static std::deque<std::string> g_pred_storage;
static std::mutex g_pred_mutex;

/* Reset the logic-variable + predicate interning tables. Wired to
 * reset-tests! and exposed for embedders that need test isolation
 * between REPL sessions. Not thread-safe by design — call from the
 * main thread between test batches, not while logic ops are in
 * flight. Storage deques are retained so any lingering C-string
 * pointers from prior batches never dangle. */
extern "C" void eshkol_logic_registry_reset(void) {
    {
        std::lock_guard<std::mutex> lk(g_pred_mutex);
        g_pred_table.clear();
    }
    {
        std::lock_guard<std::mutex> lk(g_var_mutex);
        g_var_names.clear();
        g_var_name_to_id.clear();
        g_var_count.store(0, std::memory_order_release);
    }
}

/**
 * @brief Intern @p name into the global predicate string pool, returning a stable pointer.
 *
 * Performs O(1) hash lookup (under g_pred_mutex) and returns the existing
 * interned pointer if found; otherwise stores a full-length copy in the
 * pointer-stable deque and registers it in the hash table.
 */
extern "C" const char* eshkol_intern_predicate(const char* name) {
    if (!name) return nullptr;
    std::string_view key(name);

    std::lock_guard<std::mutex> lock(g_pred_mutex);
    auto it = g_pred_table.find(key);
    if (it != g_pred_table.end()) {
        return it->second;
    }

    g_pred_storage.emplace_back(name);
    const std::string& stored = g_pred_storage.back();
    const char* ptr = stored.c_str();
    g_pred_table.emplace(std::string_view(stored), ptr);
    return ptr;
}

/**
 * @brief Create or look up a logic variable by name, returning its stable var_id.
 *
 * Holds g_var_mutex for the duration of the O(1) lookup-or-register step so
 * concurrent callers never race to register the same name twice. Supports
 * arbitrarily many variables and arbitrarily long names without truncation.
 *
 * @param name Variable name (e.g. "x" for `?x`); must be non-NULL.
 * @return Unique var_id, or UINT64_MAX if @p name is NULL.
 */
extern "C" uint64_t eshkol_make_logic_var(const char* name) {
    if (!name) return UINT64_MAX;
    std::string_view key(name);

    std::lock_guard<std::mutex> lock(g_var_mutex);
    auto it = g_var_name_to_id.find(key);
    if (it != g_var_name_to_id.end()) {
        return it->second;
    }

    uint64_t id = static_cast<uint64_t>(g_var_names.size());
    g_var_name_storage.emplace_back(name);
    const std::string& stored = g_var_name_storage.back();
    const char* ptr = stored.c_str();
    g_var_names.push_back(ptr);
    g_var_name_to_id.emplace(std::string_view(stored), id);
    g_var_count.store(id + 1, std::memory_order_release);
    return id;
}

/** Look up the registered name for @p var_id, or NULL if out of range. */
extern "C" const char* eshkol_logic_var_name(uint64_t var_id) {
    std::lock_guard<std::mutex> lock(g_var_mutex);
    if (var_id >= g_var_names.size()) return NULL;
    return g_var_names[var_id];
}

/**
 * @brief THE logic-variable predicate for the native runtime.
 *
 * A term is a logic variable when it is either
 *   - an ESHKOL_VALUE_LOGIC_VAR immediate (what a `?x` literal compiles to),
 *     or
 *   - an interned SYMBOL whose spelling begins with `?` — which is what a
 *     `?`-prefixed token inside a quoted datum, or a symbol produced at
 *     runtime by `read`/`string->symbol`/`kb-load`, arrives as.
 *
 * Both spellings map onto the SAME variable id (the name, `?` included, is
 * the identity), so `(kb-query kb '(parent alice ?child))` and
 * `(kb-query kb (make-fact 'parent 'alice ?child))` bind the same variable.
 * Every dispatch site — `logic-var?`, unification, walk, the occurs check
 * and the KB matcher — goes through this one function, so they cannot
 * disagree.
 *
 * @param tv Term to test (NULL is not a logic variable).
 * @param out_id Receives the interned variable id when non-NULL.
 * @return true if @p tv denotes a logic variable.
 */
extern "C" bool eshkol_logic_var_id_of(const eshkol_tagged_value_t* tv,
                                        uint64_t* out_id) {
    if (!tv) return false;
    if (tv->type == ESHKOL_VALUE_LOGIC_VAR) {
        if (out_id) *out_id = (uint64_t)tv->data.int_val;
        return true;
    }
    if (tv->type == ESHKOL_VALUE_HEAP_PTR && tv->data.ptr_val) {
        eshkol_object_header_active_t* h = ESHKOL_GET_HEADER((void*)tv->data.ptr_val);
        if (h && h->subtype == HEAP_SUBTYPE_SYMBOL) {
            const char* s = (const char*)(uintptr_t)tv->data.ptr_val;
            if (s && s[0] == '?' && s[1] != '\0') {
                if (out_id) *out_id = eshkol_make_logic_var(s);
                return true;
            }
        }
    }
    return false;
}

/** Check whether a tagged value is a logic variable — the boolean face of
 *  eshkol_logic_var_id_of(), and what `(logic-var? x)` answers with. */
extern "C" bool eshkol_is_logic_var(const eshkol_tagged_value_t* tv) {
    return eshkol_logic_var_id_of(tv, nullptr);
}

/** Rewrite a `?`-prefixed symbol into the canonical LOGIC_VAR immediate so
 *  that unification, walk and the occurs check only ever see one spelling.
 *  Any other term is returned unchanged. */
static eshkol_tagged_value_t canonicalize_logic_var(const eshkol_tagged_value_t& tv) {
    uint64_t id = 0;
    if (tv.type != ESHKOL_VALUE_LOGIC_VAR && eshkol_logic_var_id_of(&tv, &id)) {
        eshkol_tagged_value_t out;
        memset(&out, 0, sizeof(out));
        out.type = ESHKOL_VALUE_LOGIC_VAR;
        out.data.int_val = (int64_t)id;
        return out;
    }
    return tv;
}

/* ===== Arena Allocation Helpers ===== */

/* Forward declaration — defined in arena_memory.cpp */
extern "C" void* arena_allocate_with_header(arena_t* arena, size_t data_size,
                                             uint8_t subtype, uint8_t flags);

/* Forward declaration for cons cell creation */
extern "C" void* arena_allocate_aligned(arena_t* arena, size_t size, size_t alignment);

/** Allocate a substitution with room for @p capacity (var_id, term) bindings
 *  (SUBST_VAR_IDS/SUBST_TERMS trailer layout); num_bindings starts at 0. */
static eshkol_substitution_t* alloc_substitution(arena_t* arena, uint32_t capacity) {
    size_t data_size = sizeof(eshkol_substitution_t)
                     + capacity * sizeof(uint64_t)
                     + capacity * sizeof(eshkol_tagged_value_t);
    eshkol_substitution_t* s = (eshkol_substitution_t*)arena_allocate_with_header(
        arena, data_size, HEAP_SUBTYPE_SUBSTITUTION, 0);
    if (s) {
        s->num_bindings = 0;
        s->capacity = capacity;
        s->hamt_root = NULL;
    }
    return s;
}

/** Allocate a zero-initialized eshkol_fact_t with room for @p arity trailing
 *  argument slots (FACT_ARGS layout); predicate starts unset (0). */
static eshkol_fact_t* alloc_fact(arena_t* arena, uint32_t arity) {
    size_t data_size = sizeof(eshkol_fact_t)
                     + arity * sizeof(eshkol_tagged_value_t);
    eshkol_fact_t* f = (eshkol_fact_t*)arena_allocate_with_header(
        arena, data_size, HEAP_SUBTYPE_FACT, 0);
    if (f) {
        f->predicate = 0;
        f->arity = arity;
        f->_pad = 0;
    }
    return f;
}

/** Allocate a bare (uninitialized fields) eshkol_knowledge_base_t header. */
static eshkol_knowledge_base_t* alloc_kb(arena_t* arena) {
    eshkol_knowledge_base_t* kb = (eshkol_knowledge_base_t*)arena_allocate_with_header(
        arena, sizeof(eshkol_knowledge_base_t), HEAP_SUBTYPE_KNOWLEDGE_BASE, 0);
    return kb;
}

/* ===== Substitution (Inline <= 8 + Persistent 32-Way Salted HAMT) ===== */

#define SUBST_INLINE_MAX 8
#define SUBST_HAMT_BITS  5
#define SUBST_HAMT_MASK  31u
#define SUBST_HAMT_MAX_DEPTH 12 /* 12 * 5 = 60 hash bits */

static uint64_t subst_get_salt() {
    static const uint64_t salt = []() -> uint64_t {
        uint64_t x = (uint64_t)(uintptr_t)&g_var_count ^ 0x9e3779b97f4a7c15ULL;
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x | 1ULL;
    }();
    return salt;
}

static inline uint64_t subst_salted_hash(uint64_t var_id) {
    uint64_t x = var_id ^ subst_get_salt();
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t subst_popcount32(uint32_t v) {
    return (uint32_t)__builtin_popcount(v);
}

static eshkol_subst_hamt_node_t* subst_hamt_make_leaf1(
    arena_t* arena, uint64_t var_id, const eshkol_tagged_value_t* term) {
    auto* node = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
        arena, sizeof(eshkol_subst_hamt_node_t), 8);
    if (!node) return NULL;
    uint64_t* ids = (uint64_t*)arena_allocate_aligned(arena, sizeof(uint64_t), 8);
    auto* terms = (eshkol_tagged_value_t*)arena_allocate_aligned(
        arena, sizeof(eshkol_tagged_value_t), 8);
    if (!ids || !terms) return NULL;
    ids[0] = var_id;
    terms[0] = *term;
    node->bitmap = 0;
    node->count = 1;
    node->leaf_ids = ids;
    node->leaf_terms = terms;
    node->children = NULL;
    return node;
}

static eshkol_subst_hamt_node_t* subst_hamt_insert(
    arena_t* arena,
    const eshkol_subst_hamt_node_t* node,
    uint64_t var_id,
    uint64_t hash,
    const eshkol_tagged_value_t* term,
    uint32_t depth,
    bool* inserted_new) {
    if (!node) {
        *inserted_new = true;
        return subst_hamt_make_leaf1(arena, var_id, term);
    }

    if (node->bitmap == 0) {
        /* Leaf / collision bucket */
        for (uint32_t i = 0; i < node->count; i++) {
            if (node->leaf_ids[i] == var_id) {
                /* Replace existing binding immutably */
                *inserted_new = false;
                auto* copy = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
                    arena, sizeof(eshkol_subst_hamt_node_t), 8);
                auto* terms = (eshkol_tagged_value_t*)arena_allocate_aligned(
                    arena, (size_t)node->count * sizeof(eshkol_tagged_value_t), 8);
                if (!copy || !terms) return NULL;
                memcpy(terms, node->leaf_terms, (size_t)node->count * sizeof(eshkol_tagged_value_t));
                terms[i] = *term;
                copy->bitmap = 0;
                copy->count = node->count;
                copy->leaf_ids = node->leaf_ids;
                copy->leaf_terms = terms;
                copy->children = NULL;
                return copy;
            }
        }

        if (depth >= SUBST_HAMT_MAX_DEPTH) {
            /* Append to collision leaf bucket */
            *inserted_new = true;
            uint32_t nc = node->count + 1;
            auto* copy = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
                arena, sizeof(eshkol_subst_hamt_node_t), 8);
            auto* ids = (uint64_t*)arena_allocate_aligned(arena, (size_t)nc * sizeof(uint64_t), 8);
            auto* terms = (eshkol_tagged_value_t*)arena_allocate_aligned(
                arena, (size_t)nc * sizeof(eshkol_tagged_value_t), 8);
            if (!copy || !ids || !terms) return NULL;
            memcpy(ids, node->leaf_ids, (size_t)node->count * sizeof(uint64_t));
            memcpy(terms, node->leaf_terms, (size_t)node->count * sizeof(eshkol_tagged_value_t));
            ids[node->count] = var_id;
            terms[node->count] = *term;
            copy->bitmap = 0;
            copy->count = nc;
            copy->leaf_ids = ids;
            copy->leaf_terms = terms;
            copy->children = NULL;
            return copy;
        }

        /* Split single-entry leaf into internal 32-way node */
        uint64_t old_id = node->leaf_ids[0];
        uint64_t old_hash = subst_salted_hash(old_id);
        uint32_t old_chunk = (uint32_t)((old_hash >> (depth * SUBST_HAMT_BITS)) & SUBST_HAMT_MASK);
        uint32_t new_chunk = (uint32_t)((hash >> (depth * SUBST_HAMT_BITS)) & SUBST_HAMT_MASK);

        auto* internal = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
            arena, sizeof(eshkol_subst_hamt_node_t), 8);
        if (!internal) return NULL;
        internal->leaf_ids = NULL;
        internal->leaf_terms = NULL;

        if (old_chunk == new_chunk) {
            eshkol_subst_hamt_node_t* sub = subst_hamt_insert(
                arena, node, var_id, hash, term, depth + 1, inserted_new);
            if (!sub) return NULL;
            auto** children = (eshkol_subst_hamt_node_t**)arena_allocate_aligned(
                arena, sizeof(eshkol_subst_hamt_node_t*), 8);
            if (!children) return NULL;
            children[0] = sub;
            internal->bitmap = 1u << old_chunk;
            internal->count = 1;
            internal->children = children;
            return internal;
        } else {
            *inserted_new = true;
            eshkol_subst_hamt_node_t* new_leaf = subst_hamt_make_leaf1(arena, var_id, term);
            if (!new_leaf) return NULL;
            auto** children = (eshkol_subst_hamt_node_t**)arena_allocate_aligned(
                arena, 2 * sizeof(eshkol_subst_hamt_node_t*), 8);
            if (!children) return NULL;
            internal->bitmap = (1u << old_chunk) | (1u << new_chunk);
            internal->count = 2;
            if (old_chunk < new_chunk) {
                children[0] = const_cast<eshkol_subst_hamt_node_t*>(node);
                children[1] = new_leaf;
            } else {
                children[0] = new_leaf;
                children[1] = const_cast<eshkol_subst_hamt_node_t*>(node);
            }
            internal->children = children;
            return internal;
        }
    }

    /* Internal 32-way bitmap node: path-copy O(1) */
    uint32_t chunk = (uint32_t)((hash >> (depth * SUBST_HAMT_BITS)) & SUBST_HAMT_MASK);
    uint32_t bit = 1u << chunk;
    uint32_t idx = subst_popcount32(node->bitmap & (bit - 1u));

    if (node->bitmap & bit) {
        eshkol_subst_hamt_node_t* updated = subst_hamt_insert(
            arena, node->children[idx], var_id, hash, term, depth + 1, inserted_new);
        if (!updated) return NULL;
        auto* copy = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
            arena, sizeof(eshkol_subst_hamt_node_t), 8);
        auto** children = (eshkol_subst_hamt_node_t**)arena_allocate_aligned(
            arena, (size_t)node->count * sizeof(eshkol_subst_hamt_node_t*), 8);
        if (!copy || !children) return NULL;
        memcpy(children, node->children, (size_t)node->count * sizeof(eshkol_subst_hamt_node_t*));
        children[idx] = updated;
        copy->bitmap = node->bitmap;
        copy->count = node->count;
        copy->leaf_ids = NULL;
        copy->leaf_terms = NULL;
        copy->children = children;
        return copy;
    } else {
        *inserted_new = true;
        eshkol_subst_hamt_node_t* new_leaf = subst_hamt_make_leaf1(arena, var_id, term);
        if (!new_leaf) return NULL;
        uint32_t nc = node->count + 1;
        auto* copy = (eshkol_subst_hamt_node_t*)arena_allocate_aligned(
            arena, sizeof(eshkol_subst_hamt_node_t), 8);
        auto** children = (eshkol_subst_hamt_node_t**)arena_allocate_aligned(
            arena, (size_t)nc * sizeof(eshkol_subst_hamt_node_t*), 8);
        if (!copy || !children) return NULL;
        if (idx > 0) memcpy(children, node->children, (size_t)idx * sizeof(eshkol_subst_hamt_node_t*));
        children[idx] = new_leaf;
        if (idx < node->count) {
            memcpy(children + idx + 1, node->children + idx,
                   (size_t)(node->count - idx) * sizeof(eshkol_subst_hamt_node_t*));
        }
        copy->bitmap = node->bitmap | bit;
        copy->count = nc;
        copy->leaf_ids = NULL;
        copy->leaf_terms = NULL;
        copy->children = children;
        return copy;
    }
}

static const eshkol_tagged_value_t* subst_hamt_lookup(
    const eshkol_subst_hamt_node_t* node, uint64_t var_id, uint64_t hash) {
    uint32_t depth = 0;
    while (node) {
        if (node->bitmap == 0) {
            for (uint32_t i = 0; i < node->count; i++) {
                if (node->leaf_ids[i] == var_id) return &node->leaf_terms[i];
            }
            return NULL;
        }
        uint32_t chunk = (uint32_t)((hash >> (depth * SUBST_HAMT_BITS)) & SUBST_HAMT_MASK);
        uint32_t bit = 1u << chunk;
        if ((node->bitmap & bit) == 0) return NULL;
        uint32_t idx = subst_popcount32(node->bitmap & (bit - 1u));
        node = node->children[idx];
        depth++;
    }
    return NULL;
}

/**
 * @brief Create an empty substitution with the given initial @p capacity.
 * @param capacity Initial binding capacity; 0 is replaced with a default of 8.
 * @return New empty substitution, or NULL if @p arena is NULL or allocation fails.
 */
extern "C" eshkol_substitution_t* eshkol_make_substitution(arena_t* arena, uint32_t capacity) {
    if (!arena) return NULL;
    if (capacity == 0) capacity = SUBST_INLINE_MAX;
    return alloc_substitution(arena, capacity);
}

/**
 * @brief Immutably extend @p s with a new (var_id -> term) binding.
 *
 * Uses a compact inline array up to SUBST_INLINE_MAX (8) bindings, and
 * promotes to a persistent 32-way salted HAMT beyond that so extend and
 * lookup stay O(log_32 N) with path-copy persistence.
 */
extern "C" eshkol_substitution_t* eshkol_extend_subst(arena_t* arena,
    const eshkol_substitution_t* s, uint64_t var_id,
    const eshkol_tagged_value_t* term) {
    if (!arena || !term) return NULL;

    uint32_t old_bindings = s ? s->num_bindings : 0;

    if ((s && s->hamt_root) || old_bindings >= SUBST_INLINE_MAX) {
        eshkol_subst_hamt_node_t* root = s ? s->hamt_root : NULL;
        if (!root && s && old_bindings > 0) {
            const uint64_t* old_ids = SUBST_VAR_IDS(s);
            const eshkol_tagged_value_t* old_terms = SUBST_TERMS(s);
            for (uint32_t i = 0; i < old_bindings; i++) {
                bool dummy = false;
                root = subst_hamt_insert(arena, root, old_ids[i],
                                         subst_salted_hash(old_ids[i]),
                                         &old_terms[i], 0, &dummy);
                if (!root) return NULL;
            }
        }
        bool inserted_new = false;
        eshkol_subst_hamt_node_t* new_root = subst_hamt_insert(
            arena, root, var_id, subst_salted_hash(var_id), term, 0, &inserted_new);
        if (!new_root) return NULL;
        eshkol_substitution_t* new_s = alloc_substitution(arena, 0);
        if (!new_s) return NULL;
        new_s->hamt_root = new_root;
        new_s->num_bindings = old_bindings + (inserted_new ? 1u : 0u);
        return new_s;
    }

    uint32_t new_capacity = SUBST_INLINE_MAX;
    eshkol_substitution_t* new_s = alloc_substitution(arena, new_capacity);
    if (!new_s) return NULL;

    uint64_t* ids = SUBST_VAR_IDS(new_s);
    eshkol_tagged_value_t* terms = SUBST_TERMS(new_s);
    if (s && old_bindings > 0) {
        const uint64_t* old_ids = SUBST_VAR_IDS(s);
        const eshkol_tagged_value_t* old_terms = SUBST_TERMS(s);
        memcpy(ids, old_ids, old_bindings * sizeof(uint64_t));
        memcpy(terms, old_terms, old_bindings * sizeof(eshkol_tagged_value_t));
        for (uint32_t i = 0; i < old_bindings; i++) {
            if (ids[i] == var_id) {
                terms[i] = *term;
                new_s->num_bindings = old_bindings;
                return new_s;
            }
        }
    }

    ids[old_bindings] = var_id;
    terms[old_bindings] = *term;
    new_s->num_bindings = old_bindings + 1;
    return new_s;
}

/** Look up @p var_id in @p s (inline scan for <=8 bindings, salted 32-way HAMT above). */
extern "C" const eshkol_tagged_value_t* eshkol_subst_lookup(
    const eshkol_substitution_t* s, uint64_t var_id) {
    if (!s) return NULL;
    if (s->hamt_root) {
        return subst_hamt_lookup(s->hamt_root, var_id, subst_salted_hash(var_id));
    }
    const uint64_t* ids = SUBST_VAR_IDS(s);
    const eshkol_tagged_value_t* terms = SUBST_TERMS(s);
    for (uint32_t i = 0; i < s->num_bindings; i++) {
        if (ids[i] == var_id) {
            return &terms[i];
        }
    }
    return NULL;
}

/* ===== Walk ===== */

/**
 * @brief Shallow-resolve @p term by following variable-binding chains in @p subst.
 *
 * If @p term is a logic variable bound in @p subst, follows the chain of
 * bindings (?x -> ?y -> 42 resolves to 42) until reaching an unbound
 * variable or a non-variable value. Does not recurse into compound
 * structures — see eshkol_walk_deep() for that.
 *
 * @param term Term to resolve; if NULL, returns tagged NULL.
 * @param subst Substitution to resolve against, or NULL (term returned as-is if a variable).
 * @return The resolved term (copy, not a fresh allocation).
 */
extern "C" eshkol_tagged_value_t eshkol_walk(const eshkol_tagged_value_t* term,
    const eshkol_substitution_t* subst) {
    if (!term) {
        eshkol_tagged_value_t null_val;
        memset(&null_val, 0, sizeof(null_val));
        null_val.type = ESHKOL_VALUE_NULL;
        return null_val;
    }

    /* A `?`-prefixed symbol denotes the same variable as the `?x` immediate,
     * so canonicalize before following the chain — otherwise `(walk '?x s)`
     * would return the symbol untouched while `(walk ?x s)` resolved. */
    eshkol_tagged_value_t current = canonicalize_logic_var(*term);

    /* Follow variable chains */
    while (current.type == ESHKOL_VALUE_LOGIC_VAR && subst) {
        uint64_t var_id = current.data.int_val;
        const eshkol_tagged_value_t* bound = eshkol_subst_lookup(subst, var_id);
        if (!bound) break; /* unbound variable */
        current = *bound;
    }

    return current;
}

static const int WALK_DEEP_MAX_DEPTH = 10000;

/**
 * @brief Recursive worker for eshkol_walk_deep(): shallow-walk, then recurse into fact arguments.
 *
 * Shallow-walks @p term, and if the result is a fact, allocates a new fact
 * with each argument itself recursively walk-deep'd, so the whole compound
 * structure comes back fully resolved. Bails out (returning the term as-is)
 * past WALK_DEEP_MAX_DEPTH to guard against pathological/cyclic structures.
 *
 * @param arena Arena for any new fact copies created along the way.
 * @param term Term to deep-resolve.
 * @param subst Substitution to resolve against.
 * @param depth Current recursion depth (0 at the top-level call).
 * @return Fully resolved (possibly newly-allocated) term.
 */
static eshkol_tagged_value_t walk_deep_impl(arena_t* arena,
    const eshkol_tagged_value_t* term, const eshkol_substitution_t* subst, int depth) {
    if (!term || !arena) {
        eshkol_tagged_value_t null_val;
        memset(&null_val, 0, sizeof(null_val));
        null_val.type = ESHKOL_VALUE_NULL;
        return null_val;
    }

    if (depth > WALK_DEEP_MAX_DEPTH) {
        eshkol_warn("walk_deep: depth limit exceeded (%d), returning as-is", depth);
        return *term;
    }

    eshkol_tagged_value_t walked = eshkol_walk(term, subst);

    /* If it's a fact, recursively walk its arguments */
    if (walked.type == ESHKOL_VALUE_HEAP_PTR && walked.data.ptr_val) {
        eshkol_object_header_active_t* header = ESHKOL_GET_HEADER((void*)walked.data.ptr_val);
        if (header->subtype == HEAP_SUBTYPE_FACT) {
            eshkol_fact_t* fact = (eshkol_fact_t*)walked.data.ptr_val;
            eshkol_tagged_value_t* args = FACT_ARGS(fact);

            /* Create new fact with walked arguments */
            eshkol_fact_t* new_fact = alloc_fact(arena, fact->arity);
            if (!new_fact) return walked;
            new_fact->predicate = fact->predicate;
            eshkol_tagged_value_t* new_args = FACT_ARGS(new_fact);

            for (uint32_t i = 0; i < fact->arity; i++) {
                new_args[i] = walk_deep_impl(arena, &args[i], subst, depth + 1);
            }

            eshkol_tagged_value_t result;
            memset(&result, 0, sizeof(result));
            result.type = ESHKOL_VALUE_HEAP_PTR;
            result.data.ptr_val = (uint64_t)new_fact;
            return result;
        }
    }

    return walked;
}

/**
 * @brief Deep-resolve @p term, recursively walking inside compound (fact) structures.
 * @return A fully resolved copy of @p term, with any bound logic variables (at any depth) replaced by their values.
 */
extern "C" eshkol_tagged_value_t eshkol_walk_deep(arena_t* arena,
    const eshkol_tagged_value_t* term, const eshkol_substitution_t* subst) {
    return walk_deep_impl(arena, term, subst, 0);
}

/* ===== Occurs Check ===== */

static const int OCCURS_CHECK_MAX_DEPTH = 1000;

/**
 * @brief Recursive worker for occurs(): checks whether @p var_id appears (bound or free) in @p term.
 *
 * Walks @p term; if it resolves to @p var_id directly, returns true. If it
 * resolves to a fact, recurses into each argument. Returns false past
 * OCCURS_CHECK_MAX_DEPTH as a safety limit against runaway recursion.
 */
static bool occurs_impl(uint64_t var_id, const eshkol_tagged_value_t* term,
                        const eshkol_substitution_t* subst, int depth) {
    if (depth > OCCURS_CHECK_MAX_DEPTH) return false; /* safety limit */

    eshkol_tagged_value_t walked = eshkol_walk(term, subst);

    if (walked.type == ESHKOL_VALUE_LOGIC_VAR) {
        return walked.data.int_val == (int64_t)var_id;
    }

    /* Recurse into compound terms: facts AND cons cells.  The documented
     * `(unify ?x (list ?x) s)` builds a runtime CONS, not a fact, so
     * checking only facts let it succeed and produce the circular binding
     * the occurs check exists to reject. */
    if (walked.type == ESHKOL_VALUE_HEAP_PTR && walked.data.ptr_val) {
        eshkol_object_header_active_t* header = ESHKOL_GET_HEADER((void*)walked.data.ptr_val);
        if (header->subtype == HEAP_SUBTYPE_FACT) {
            eshkol_fact_t* fact = (eshkol_fact_t*)walked.data.ptr_val;
            eshkol_tagged_value_t* args = FACT_ARGS(fact);
            for (uint32_t i = 0; i < fact->arity; i++) {
                if (occurs_impl(var_id, &args[i], subst, depth + 1)) return true;
            }
        } else if (header->subtype == HEAP_SUBTYPE_CONS) {
            const eshkol_tagged_value_t* cell =
                (const eshkol_tagged_value_t*)(uintptr_t)walked.data.ptr_val;
            if (occurs_impl(var_id, &cell[0], subst, depth + 1)) return true;
            if (occurs_impl(var_id, &cell[1], subst, depth + 1)) return true;
        }
    }

    return false;
}

/** Occurs check: true if @p var_id appears anywhere within @p term under @p subst
 *  (used by eshkol_unify() to reject circular bindings like ?x = f(?x)). */
static bool occurs(uint64_t var_id, const eshkol_tagged_value_t* term,
                   const eshkol_substitution_t* subst) {
    return occurs_impl(var_id, term, subst, 0);
}

/* ===== Tagged Value Comparison ===== */

/* Canonical structural equality — defined in arena_memory.cpp.
 * We delegate to it so unification sees the same equivalence as (equal? ...):
 * strings compare by content, cons cells recursively, bignums by numeric value.
 * Pointer equality is preserved as a fast-path inside eshkol_deep_equal. */
extern "C" bool eshkol_deep_equal(const eshkol_tagged_value_t* val1,
                                   const eshkol_tagged_value_t* val2);

/** Structural equality for unification: logic variables compare by id,
 *  everything else delegates to eshkol_deep_equal(). */
static bool tagged_values_equal(const eshkol_tagged_value_t* a,
                                const eshkol_tagged_value_t* b) {
    /* Logic variables unify by id — deep_equal does not know about them,
     * so handle that case explicitly before delegating. */
    if (a->type == ESHKOL_VALUE_LOGIC_VAR && b->type == ESHKOL_VALUE_LOGIC_VAR) {
        return a->data.int_val == b->data.int_val;
    }
    return eshkol_deep_equal(a, b);
}

/* ===== Unification ===== */

/**
 * @brief Unify two terms under @p subst (Robinson's algorithm with occurs check).
 *
 * Walks both terms, then: if they're already equal (tagged_values_equal),
 * returns @p subst unchanged; if either is an unbound logic variable, binds
 * it to the other term (after an occurs check, failing on circular
 * bindings); if both are facts, requires matching (interned or
 * string-compared) predicate and arity and recursively unifies each
 * argument pair, threading the substitution through. Any other combination
 * of types fails.
 *
 * @param arena Arena for any new substitutions created via eshkol_extend_subst().
 * @param t1 First term to unify.
 * @param t2 Second term to unify.
 * @param subst Substitution to unify under (may be NULL for empty).
 * @return Extended substitution on success, or NULL on unification failure or invalid input.
 */
extern "C" eshkol_substitution_t* eshkol_unify(arena_t* arena,
    const eshkol_tagged_value_t* t1, const eshkol_tagged_value_t* t2,
    const eshkol_substitution_t* subst) {
    if (!arena || !t1 || !t2) return NULL;

    /* Walk both terms */
    eshkol_tagged_value_t w1 = eshkol_walk(t1, subst);
    eshkol_tagged_value_t w2 = eshkol_walk(t2, subst);

    /* If identical (including same logic variable), succeed */
    if (tagged_values_equal(&w1, &w2)) {
        /* Return the substitution as-is (cast away const for return) */
        return (eshkol_substitution_t*)subst;
    }

    /* If w1 is a logic variable, bind it */
    if (w1.type == ESHKOL_VALUE_LOGIC_VAR) {
        uint64_t var_id = (uint64_t)w1.data.int_val;
        if (occurs(var_id, &w2, subst)) return NULL; /* occurs check */
        return eshkol_extend_subst(arena, subst, var_id, &w2);
    }

    /* If w2 is a logic variable, bind it */
    if (w2.type == ESHKOL_VALUE_LOGIC_VAR) {
        uint64_t var_id = (uint64_t)w2.data.int_val;
        if (occurs(var_id, &w1, subst)) return NULL; /* occurs check */
        return eshkol_extend_subst(arena, subst, var_id, &w1);
    }

    /* Structural unification of facts */
    if (w1.type == ESHKOL_VALUE_HEAP_PTR && w2.type == ESHKOL_VALUE_HEAP_PTR &&
        w1.data.ptr_val && w2.data.ptr_val) {
        eshkol_object_header_active_t* h1 = ESHKOL_GET_HEADER((void*)w1.data.ptr_val);
        eshkol_object_header_active_t* h2 = ESHKOL_GET_HEADER((void*)w2.data.ptr_val);

        if (h1->subtype == HEAP_SUBTYPE_FACT && h2->subtype == HEAP_SUBTYPE_FACT) {
            eshkol_fact_t* f1 = (eshkol_fact_t*)w1.data.ptr_val;
            eshkol_fact_t* f2 = (eshkol_fact_t*)w2.data.ptr_val;

            /* Check predicate equality — pointer comparison for interned predicates.
             * All fact predicates MUST go through intern_predicate() so this is safe. */
            if (f1->predicate != f2->predicate) {
                /* Fallback: string comparison for non-interned predicates (e.g. kb-load).
                 * This is the defensive path — intern_predicate should be used at creation. */
                const char* p1 = (const char*)(uintptr_t)f1->predicate;
                const char* p2 = (const char*)(uintptr_t)f2->predicate;
                if (!p1 || !p2 || strcmp(p1, p2) != 0) return NULL;
            }
            /* Check arity */
            if (f1->arity != f2->arity) return NULL;

            /* Unify each argument pair */
            eshkol_substitution_t* current = (eshkol_substitution_t*)subst;
            eshkol_tagged_value_t* args1 = FACT_ARGS(f1);
            eshkol_tagged_value_t* args2 = FACT_ARGS(f2);

            for (uint32_t i = 0; i < f1->arity; i++) {
                current = eshkol_unify(arena, &args1[i], &args2[i], current);
                if (!current) return NULL; /* unification failed */
            }

            return current;
        }

        /* Structural unification of cons cells — step 5 of the documented
         * algorithm: unify the cars, then unify the cdrs under the resulting
         * substitution.  Without it a nested pattern such as
         * `(kb-query kb '(edge (node a) ?to))` could only match by pointer
         * identity, so a sub-list argument never unified. */
        if (h1->subtype == HEAP_SUBTYPE_CONS && h2->subtype == HEAP_SUBTYPE_CONS) {
            const eshkol_tagged_value_t* c1 =
                (const eshkol_tagged_value_t*)(uintptr_t)w1.data.ptr_val;
            const eshkol_tagged_value_t* c2 =
                (const eshkol_tagged_value_t*)(uintptr_t)w2.data.ptr_val;
            eshkol_substitution_t* after_car =
                eshkol_unify(arena, &c1[0], &c2[0], subst);
            if (!after_car) return NULL;
            return eshkol_unify(arena, &c1[1], &c2[1], after_car);
        }
    }

    /* No other cases match -> failure */
    return NULL;
}

/* ===== Facts ===== */

/**
 * @brief Create a fact with the given @p predicate symbol pointer and @p arity arguments.
 * @param predicate Pointer to an interned predicate symbol (see eshkol_intern_predicate()).
 * @param args Array of @p arity tagged argument values to copy in, or NULL if arity is 0.
 * @return New fact, or NULL if @p arena is NULL or allocation fails.
 */
extern "C" eshkol_fact_t* eshkol_make_fact(arena_t* arena, uint64_t predicate,
    const eshkol_tagged_value_t* args, uint32_t arity) {
    if (!arena) return NULL;

    eshkol_fact_t* f = alloc_fact(arena, arity);
    if (!f) return NULL;

    f->predicate = predicate;
    if (args && arity > 0) {
        eshkol_tagged_value_t* fact_args = FACT_ARGS(f);
        memcpy(fact_args, args, arity * sizeof(eshkol_tagged_value_t));
    }

    return f;
}

/* ===== Datum lists as facts =====
 *
 * `(kb-query kb '(parent alice ?child))` and `(make-fact '(parent alice bob))`
 * hand the engine a CONS LIST, not a fact.  Before this conversion existed the
 * tagged entry points cast that cons pointer straight to eshkol_fact_t* and
 * read a predicate and an arity out of cons-cell bytes — the documented query
 * form could never match, and the read itself was type confusion.  A list is
 * now converted to a real fact: a ground symbol/string head becomes the
 * interned predicate and the tail becomes the arguments; any other head means
 * predicate 0 ("matches any") with every element as an argument.  Nested lists
 * recurse, which is what lets nested patterns unify structurally.
 */

#define FACT_FROM_DATUM_MAX_DEPTH 64

/** @brief Decompose a cons cell into car/cdr pointers. */
static bool cons_parts(const eshkol_tagged_value_t* tv,
                       const eshkol_tagged_value_t** car,
                       const eshkol_tagged_value_t** cdr) {
    if (!tv || !ESHKOL_IS_CONS_COMPAT(*tv)) return false;
    const eshkol_tagged_value_t* cell =
        (const eshkol_tagged_value_t*)(uintptr_t)tv->data.ptr_val;
    if (!cell) return false;
    if (car) *car = &cell[0];
    if (cdr) *cdr = &cell[1];
    return true;
}

/** @brief True if @p tv is a HEAP_PTR carrying header subtype @p subtype. */
static bool heap_subtype_is(const eshkol_tagged_value_t* tv, uint8_t subtype) {
    if (!tv || tv->type != ESHKOL_VALUE_HEAP_PTR || !tv->data.ptr_val) return false;
    eshkol_object_header_active_t* h = ESHKOL_GET_HEADER((void*)tv->data.ptr_val);
    return h && h->subtype == subtype;
}

static eshkol_fact_t* fact_from_datum(arena_t* arena,
                                      const eshkol_tagged_value_t* datum,
                                      int depth);

/**
 * @brief Convert one list element into a fact argument.
 *
 * A nested list stays a LIST: unification recurses through cons cells
 * (eshkol_unify step 5 in API_REFERENCE), so nested patterns unify
 * structurally without a second representation, and a variable bound to a
 * sub-term walks back out as the ordinary list the caller wrote.
 */
static eshkol_tagged_value_t fact_arg_from_datum(arena_t* arena,
                                                 const eshkol_tagged_value_t* el,
                                                 int depth) {
    (void)arena; (void)depth;
    eshkol_tagged_value_t out;
    memset(&out, 0, sizeof(out));
    if (!el) { out.type = ESHKOL_VALUE_NULL; return out; }
    return canonicalize_logic_var(*el);
}

/**
 * @brief Build a fact from a `(predicate arg ...)` datum list.
 * @return The new fact, or NULL for a non-list, an improper list, an
 *         over-long list, or on allocation failure.
 */
static eshkol_fact_t* fact_from_datum(arena_t* arena,
                                      const eshkol_tagged_value_t* datum,
                                      int depth) {
    if (!arena || !datum || depth > FACT_FROM_DATUM_MAX_DEPTH) return NULL;
    if (!ESHKOL_IS_CONS_COMPAT(*datum)) return NULL;

    /* Length, rejecting improper lists (they have no faithful fact form). */
    uint32_t n = 0;
    const eshkol_tagged_value_t* cur = datum;
    const eshkol_tagged_value_t* car = NULL;
    const eshkol_tagged_value_t* cdr = NULL;
    while (cons_parts(cur, &car, &cdr)) {
        if (++n > 4096) return NULL;
        cur = cdr;
    }
    if (!cur || cur->type != ESHKOL_VALUE_NULL) return NULL;

    /* A GROUND symbol/string head becomes the interned predicate. */
    uint64_t predicate = 0;
    uint32_t first_arg = 0;
    if (cons_parts(datum, &car, &cdr) && car && !eshkol_is_logic_var(car) &&
        (heap_subtype_is(car, HEAP_SUBTYPE_SYMBOL) ||
         heap_subtype_is(car, HEAP_SUBTYPE_STRING))) {
        const char* text = (const char*)(uintptr_t)car->data.ptr_val;
        if (text) {
            predicate = (uint64_t)(uintptr_t)eshkol_intern_predicate(text);
            first_arg = 1;
        }
    }

    uint32_t arity = n - first_arg;
    eshkol_fact_t* f = alloc_fact(arena, arity);
    if (!f) return NULL;
    f->predicate = predicate;
    f->arity = arity;

    eshkol_tagged_value_t* args = FACT_ARGS(f);
    cur = datum;
    for (uint32_t i = 0; i < first_arg; i++) {
        if (!cons_parts(cur, &car, &cdr)) return NULL;
        cur = cdr;
    }
    for (uint32_t i = 0; i < arity; i++) {
        if (!cons_parts(cur, &car, &cdr)) return NULL;
        args[i] = fact_arg_from_datum(arena, car, depth + 1);
        cur = cdr;
    }
    return f;
}

/**
 * @brief Coerce a tagged value to a fact for KB assert/query.
 *
 * Accepts a real fact unchanged and converts a `(predicate arg ...)` datum
 * list.  Returns NULL for anything else, so a stray pointer can never be
 * reinterpreted as a fact.
 */
static const eshkol_fact_t* fact_operand(arena_t* arena,
                                         const eshkol_tagged_value_t* tv) {
    if (!tv) return NULL;
    if (heap_subtype_is(tv, HEAP_SUBTYPE_FACT))
        return (const eshkol_fact_t*)(uintptr_t)tv->data.ptr_val;
    return fact_from_datum(arena, tv, 0);
}

/**
 * @brief Structural equality of two facts: same predicate, same arity, and
 *        pairwise-equal arguments.
 *
 * This is EQUALITY, not unification — a logic variable matches only the same
 * logic variable, so retracting `(p ?x)` does not remove `(p 1)`.  Exposed
 * because `kb-retract!` needs to find a fact the caller rebuilt rather than
 * one they kept a pointer to.
 */
extern "C" bool eshkol_fact_equal(const eshkol_fact_t* a,
                                  const eshkol_fact_t* b) {
    if (a == b) return true;
    if (!a || !b) return false;
    if (a->arity != b->arity) return false;
    if (a->predicate != b->predicate) {
        /* Interned predicates compare by pointer; fall back to the text, the
         * same way eshkol_unify does when one escaped interning. */
        const char* p1 = (const char*)(uintptr_t)a->predicate;
        const char* p2 = (const char*)(uintptr_t)b->predicate;
        if (!p1 || !p2 || strcmp(p1, p2) != 0) return false;
    }
    const eshkol_tagged_value_t* aa = FACT_ARGS(a);
    const eshkol_tagged_value_t* ba = FACT_ARGS(b);
    for (uint32_t i = 0; i < a->arity; i++) {
        if (!tagged_values_equal(&aa[i], &ba[i])) return false;
    }
    return true;
}

/**
 * @brief Coerce a tagged value to a fact for the retract path.
 * Accepts a fact or a `(predicate arg ...)` datum list, exactly as
 * kb-assert! and kb-query do.
 */
extern "C" const eshkol_fact_t* eshkol_fact_operand(
        arena_t* arena, const eshkol_tagged_value_t* tv) {
    return fact_operand(arena, tv);
}

/* ===== Knowledge Base ===== */

#define KB_INITIAL_CAPACITY 16
#define KB_INDEX_THRESHOLD  32
#define KB_INDEX_INIT_BUCKETS 64

typedef struct kb_pred_bucket {
    uint64_t predicate;    /* 0 = empty slot */
    uint32_t count;
    uint32_t capacity;
    uint32_t* indices;     /* ascending fact indices into kb->facts[] */
} kb_pred_bucket_t;

typedef struct kb_pred_index {
    uint32_t num_buckets;  /* power of two */
    uint32_t used_buckets;
    kb_pred_bucket_t* buckets;
} kb_pred_index_t;

static inline uint64_t kb_hash_pred(uint64_t pred) {
    pred ^= pred >> 33;
    pred *= 0xff51afd7ed558ccdULL;
    pred ^= pred >> 33;
    pred *= 0xc4ceb9fe1a85ec53ULL;
    pred ^= pred >> 33;
    return pred;
}

static kb_pred_index_t* kb_index_create(arena_t* arena, uint32_t num_buckets) {
    kb_pred_index_t* idx = (kb_pred_index_t*)arena_allocate_aligned(
        arena, sizeof(kb_pred_index_t), 8);
    if (!idx) return NULL;
    kb_pred_bucket_t* buckets = (kb_pred_bucket_t*)arena_allocate_aligned(
        arena, (size_t)num_buckets * sizeof(kb_pred_bucket_t), 8);
    if (!buckets) return NULL;
    memset(buckets, 0, (size_t)num_buckets * sizeof(kb_pred_bucket_t));
    idx->num_buckets = num_buckets;
    idx->used_buckets = 0;
    idx->buckets = buckets;
    return idx;
}

static bool kb_index_rehash(arena_t* arena, kb_pred_index_t* idx, uint32_t new_buckets) {
    kb_pred_bucket_t* nb = (kb_pred_bucket_t*)arena_allocate_aligned(
        arena, (size_t)new_buckets * sizeof(kb_pred_bucket_t), 8);
    if (!nb) return false;
    memset(nb, 0, (size_t)new_buckets * sizeof(kb_pred_bucket_t));
    uint32_t mask = new_buckets - 1;
    for (uint32_t i = 0; i < idx->num_buckets; i++) {
        if (idx->buckets[i].predicate == 0) continue;
        uint32_t slot = (uint32_t)(kb_hash_pred(idx->buckets[i].predicate) & mask);
        while (nb[slot].predicate != 0) slot = (slot + 1) & mask;
        nb[slot] = idx->buckets[i];
    }
    idx->buckets = nb;
    idx->num_buckets = new_buckets;
    return true;
}

static void kb_index_insert(arena_t* arena, kb_pred_index_t* idx,
                            uint64_t pred, uint32_t fact_idx) {
    if (!arena || !idx || pred == 0) return;
    if ((idx->used_buckets + 1) * 10 >= idx->num_buckets * 7) {
        if (!kb_index_rehash(arena, idx, idx->num_buckets * 2)) return;
    }
    uint32_t mask = idx->num_buckets - 1;
    uint32_t slot = (uint32_t)(kb_hash_pred(pred) & mask);
    while (idx->buckets[slot].predicate != 0 &&
           idx->buckets[slot].predicate != pred) {
        slot = (slot + 1) & mask;
    }
    kb_pred_bucket_t* b = &idx->buckets[slot];
    if (b->predicate == 0) {
        b->predicate = pred;
        b->count = 0;
        b->capacity = 8;
        b->indices = (uint32_t*)arena_allocate_aligned(
            arena, b->capacity * sizeof(uint32_t), 8);
        if (!b->indices) {
            b->predicate = 0;
            b->capacity = 0;
            return;
        }
        idx->used_buckets++;
    } else if (b->count >= b->capacity) {
        uint32_t new_cap = b->capacity * 2;
        uint32_t* ni = (uint32_t*)arena_allocate_aligned(
            arena, (size_t)new_cap * sizeof(uint32_t), 8);
        if (!ni) return;
        memcpy(ni, b->indices, (size_t)b->count * sizeof(uint32_t));
        b->indices = ni;
        b->capacity = new_cap;
    }
    b->indices[b->count++] = fact_idx;
}

static const kb_pred_bucket_t* kb_index_find(const kb_pred_index_t* idx, uint64_t pred) {
    if (!idx || !idx->buckets || pred == 0) return NULL;
    uint32_t mask = idx->num_buckets - 1;
    uint32_t slot = (uint32_t)(kb_hash_pred(pred) & mask);
    for (uint32_t probe = 0; probe < idx->num_buckets; probe++) {
        const kb_pred_bucket_t* b = &idx->buckets[slot];
        if (b->predicate == 0) return NULL;
        if (b->predicate == pred) return b;
        slot = (slot + 1) & mask;
    }
    return NULL;
}

static void kb_build_index(arena_t* arena, eshkol_knowledge_base_t* kb) {
    kb_pred_index_t* idx = kb_index_create(arena, KB_INDEX_INIT_BUCKETS);
    if (!idx) return;
    for (uint32_t i = 0; i < kb->num_facts; i++) {
        if (kb->facts[i] && kb->facts[i]->predicate != 0) {
            kb_index_insert(arena, idx, kb->facts[i]->predicate, i);
        }
    }
    kb->pred_index = idx;
}

/** Create an empty knowledge base with an initial fact-array capacity of KB_INITIAL_CAPACITY. */
extern "C" eshkol_knowledge_base_t* eshkol_make_kb(arena_t* arena) {
    if (!arena) return NULL;

    eshkol_knowledge_base_t* kb = alloc_kb(arena);
    if (!kb) return NULL;

    kb->num_facts = 0;
    kb->capacity = KB_INITIAL_CAPACITY;
    kb->facts = (eshkol_fact_t**)arena_allocate_aligned(
        arena, KB_INITIAL_CAPACITY * sizeof(eshkol_fact_t*), 8);
    kb->pred_index = NULL;

    if (!kb->facts) {
        kb->capacity = 0;
        return NULL;
    }

    return kb;
}

/**
 * @brief Append @p fact to @p kb's fact array, growing (doubling) the array if at capacity,
 *        and maintaining the O(1) predicate hash index once num_facts >= KB_INDEX_THRESHOLD.
 * @param arena Arena used to reallocate the fact array / index when needed.
 * @param kb Knowledge base to mutate; no-op if NULL, along with any other NULL argument.
 * @param fact Fact to append.
 */
extern "C" void eshkol_kb_assert(arena_t* arena, eshkol_knowledge_base_t* kb,
    const eshkol_fact_t* fact) {
    if (!arena || !kb || !fact) return;

    /* Grow if needed */
    if (kb->num_facts >= kb->capacity) {
        uint32_t new_capacity = kb->capacity * 2;
        eshkol_fact_t** new_facts = (eshkol_fact_t**)arena_allocate_aligned(
            arena, new_capacity * sizeof(eshkol_fact_t*), 8);
        if (!new_facts) return;
        memcpy(new_facts, kb->facts, kb->num_facts * sizeof(eshkol_fact_t*));
        kb->facts = new_facts;
        kb->capacity = new_capacity;
    }

    uint32_t fact_idx = kb->num_facts++;
    kb->facts[fact_idx] = (eshkol_fact_t*)fact;

    if (kb->pred_index) {
        if (fact->predicate != 0) {
            kb_index_insert(arena, (kb_pred_index_t*)kb->pred_index, fact->predicate, fact_idx);
        }
    } else if (kb->num_facts >= KB_INDEX_THRESHOLD) {
        kb_build_index(arena, kb);
    }
}

/**
 * @brief Query @p kb for all facts unifying with @p pattern (exact arity match).
 *
 * Uses the predicate hash index when available and @p pattern->predicate is
 * non-zero for O(bucket_size) lookup, falling back to full scan for wildcard
 * predicates or small/unindexed KBs. Always emits results in KB insertion order.
 */
extern "C" eshkol_tagged_value_t eshkol_kb_query(arena_t* arena,
    const eshkol_knowledge_base_t* kb, const eshkol_fact_t* pattern,
    const eshkol_substitution_t* initial_subst) {
    eshkol_tagged_value_t null_val;
    memset(&null_val, 0, sizeof(null_val));
    null_val.type = ESHKOL_VALUE_NULL;

    if (!arena || !kb || !pattern) return null_val;

    /* Use empty substitution if none provided */
    const eshkol_substitution_t* base_subst = initial_subst;
    eshkol_substitution_t* empty = NULL;
    if (!base_subst) {
        empty = eshkol_make_substitution(arena, 8);
        base_subst = empty;
    }

    /* Scan candidate facts backwards and prepend, so the result list comes out
     * in KB insertion order — matching the bytecode VM. */
    eshkol_tagged_value_t result_list = null_val;

    const kb_pred_bucket_t* bucket = NULL;
    bool use_index = (kb->pred_index != NULL && pattern->predicate != 0);
    if (use_index) {
        bucket = kb_index_find((const kb_pred_index_t*)kb->pred_index, pattern->predicate);
        if (!bucket) return result_list;
    }

    uint32_t n_candidates = use_index ? bucket->count : kb->num_facts;
    for (uint32_t k = n_candidates; k-- > 0; ) {
        uint32_t i = use_index ? bucket->indices[k] : k;
        const eshkol_fact_t* fact = kb->facts[i];

        /* Quick check: predicate must match */
        if (pattern->predicate != 0 && fact->predicate != 0 &&
            pattern->predicate != fact->predicate) {
            continue;
        }

        /* Check arity */
        if (pattern->arity != fact->arity) continue;

        /* Try to unify pattern arguments with fact arguments */
        eshkol_substitution_t* subst = (eshkol_substitution_t*)base_subst;
        const eshkol_tagged_value_t* pat_args = FACT_ARGS(pattern);
        const eshkol_tagged_value_t* fact_args = FACT_ARGS(fact);

        bool success = true;
        for (uint32_t j = 0; j < pattern->arity; j++) {
            subst = eshkol_unify(arena, &pat_args[j], &fact_args[j], subst);
            if (!subst) {
                success = false;
                break;
            }
        }

        if (success && subst) {
            size_t cons_size = 2 * sizeof(eshkol_tagged_value_t);
            void* cons_data = arena_allocate_with_header(arena, cons_size, HEAP_SUBTYPE_CONS, 0);
            if (cons_data) {
                eshkol_tagged_value_t* car = (eshkol_tagged_value_t*)cons_data;
                eshkol_tagged_value_t* cdr = car + 1;

                memset(car, 0, sizeof(*car));
                car->type = ESHKOL_VALUE_HEAP_PTR;
                car->data.ptr_val = (uint64_t)subst;

                *cdr = result_list;

                memset(&result_list, 0, sizeof(result_list));
                result_list.type = ESHKOL_VALUE_HEAP_PTR;
                result_list.data.ptr_val = (uint64_t)cons_data;
            }
        }
    }

    return result_list;
}

/* Prefix variant: pattern arity must be <= fact arity. Unifies only the
 * first pattern->arity argument pairs. Extra fact arguments are ignored. */
extern "C" eshkol_tagged_value_t eshkol_kb_query_prefix(arena_t* arena,
    const eshkol_knowledge_base_t* kb, const eshkol_fact_t* pattern,
    const eshkol_substitution_t* initial_subst) {
    eshkol_tagged_value_t null_val;
    memset(&null_val, 0, sizeof(null_val));
    null_val.type = ESHKOL_VALUE_NULL;

    if (!arena || !kb || !pattern) return null_val;

    const eshkol_substitution_t* base_subst = initial_subst;
    eshkol_substitution_t* empty = NULL;
    if (!base_subst) {
        empty = eshkol_make_substitution(arena, 8);
        base_subst = empty;
    }

    eshkol_tagged_value_t result_list = null_val;

    const kb_pred_bucket_t* bucket = NULL;
    bool use_index = (kb->pred_index != NULL && pattern->predicate != 0);
    if (use_index) {
        bucket = kb_index_find((const kb_pred_index_t*)kb->pred_index, pattern->predicate);
        if (!bucket) return result_list;
    }

    uint32_t n_candidates = use_index ? bucket->count : kb->num_facts;
    for (uint32_t k = n_candidates; k-- > 0; ) {
        uint32_t i = use_index ? bucket->indices[k] : k;
        const eshkol_fact_t* fact = kb->facts[i];

        if (pattern->predicate != 0 && fact->predicate != 0 &&
            pattern->predicate != fact->predicate) {
            continue;
        }

        /* Prefix semantics: pattern arity must be <= fact arity */
        if (pattern->arity > fact->arity) continue;

        eshkol_substitution_t* subst = (eshkol_substitution_t*)base_subst;
        const eshkol_tagged_value_t* pat_args = FACT_ARGS(pattern);
        const eshkol_tagged_value_t* fact_args = FACT_ARGS(fact);

        bool success = true;
        for (uint32_t j = 0; j < pattern->arity; j++) {
            subst = eshkol_unify(arena, &pat_args[j], &fact_args[j], subst);
            if (!subst) {
                success = false;
                break;
            }
        }

        if (success && subst) {
            size_t cons_size = 2 * sizeof(eshkol_tagged_value_t);
            void* cons_data = arena_allocate_with_header(arena, cons_size,
                HEAP_SUBTYPE_CONS, 0);
            if (cons_data) {
                eshkol_tagged_value_t* car = (eshkol_tagged_value_t*)cons_data;
                eshkol_tagged_value_t* cdr = car + 1;
                memset(car, 0, sizeof(*car));
                car->type = ESHKOL_VALUE_HEAP_PTR;
                car->data.ptr_val = (uint64_t)subst;
                *cdr = result_list;
                memset(&result_list, 0, sizeof(result_list));
                result_list.type = ESHKOL_VALUE_HEAP_PTR;
                result_list.data.ptr_val = (uint64_t)cons_data;
            }
        }
    }

    return result_list;
}

/* ===== Tagged Value Dispatch ===== */

/**
 * @brief Tagged-value entry point for eshkol_unify(), called from LLVM codegen.
 *
 * Extracts a substitution pointer from @p subst_tv (treated as empty if not
 * a HEAP_PTR) and unifies @p t1 with @p t2 under it. Sets @p result to a
 * HEAP_PTR wrapping the extended substitution on success, or the tagged
 * NULL value (displays as `#f`) on unification failure.
 */
extern "C" void eshkol_unify_tagged(arena_t* arena,
    const eshkol_tagged_value_t* t1, const eshkol_tagged_value_t* t2,
    const eshkol_tagged_value_t* subst_tv, eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    const eshkol_substitution_t* subst = NULL;
    if (subst_tv && subst_tv->type == ESHKOL_VALUE_HEAP_PTR && subst_tv->data.ptr_val) {
        subst = (const eshkol_substitution_t*)subst_tv->data.ptr_val;
    }

    eshkol_substitution_t* unified = eshkol_unify(arena, t1, t2, subst);
    if (unified) {
        result->type = ESHKOL_VALUE_HEAP_PTR;
        result->data.ptr_val = (uint64_t)unified;
    } else {
        /* Unification failed.  API_REFERENCE: "(unify t1 t2 s) -> Substitution
         * | #f".  This used to return tagged NULL with a comment claiming it
         * "displays as #f" — it displays as `()`, which is TRUE in Scheme, so
         * `(if (unify a b s) ...)` took the success branch on failure.  Return
         * the boolean the contract promises.  (kb-query's no-match result stays
         * `()`: that one really is an empty list of solutions.) */
        result->type = ESHKOL_VALUE_BOOL;
        result->flags = 0;
        result->reserved = 0;
        result->data.raw_val = 0;
    }
}

/**
 * @brief Tagged-value entry point for eshkol_walk(), called from LLVM codegen.
 *
 * Extracts a substitution pointer from @p subst_tv (treated as empty if not
 * a HEAP_PTR) and writes the shallow-walked result of @p term into @p result.
 */
extern "C" void eshkol_walk_tagged(
    const eshkol_tagged_value_t* term, const eshkol_tagged_value_t* subst_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    const eshkol_substitution_t* subst = NULL;
    if (subst_tv && subst_tv->type == ESHKOL_VALUE_HEAP_PTR && subst_tv->data.ptr_val) {
        subst = (const eshkol_substitution_t*)subst_tv->data.ptr_val;
    }

    *result = eshkol_walk(term, subst);
}

/**
 * @brief Tagged-value entry point for eshkol_make_fact(), called from LLVM codegen.
 *
 * @p pred must be a HEAP_PTR to a symbol/string; its text is interned via
 * eshkol_intern_predicate() so later unification/KB lookups can compare by
 * pointer. Builds a fact with @p arity arguments copied from @p args. Sets
 * @p result to a HEAP_PTR wrapping the new fact on success, or the tagged
 * NULL value if @p arena/@p pred is missing or allocation fails.
 */
extern "C" void eshkol_make_fact_tagged(arena_t* arena,
    const eshkol_tagged_value_t* pred, const eshkol_tagged_value_t* args,
    int32_t arity, eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !pred) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    /* `(make-fact '(parent alice bob))` — a single datum-list argument — is
     * the spelling the site examples and the VM prelude use, and it means the
     * same fact as `(make-fact 'parent 'alice 'bob)`.  Without this the list
     * pointer was interned as if it were the predicate's characters. */
    if (arity == 0 && ESHKOL_IS_CONS_COMPAT(*pred)) {
        eshkol_fact_t* from_list = fact_from_datum(arena, pred, 0);
        if (from_list) {
            result->type = ESHKOL_VALUE_HEAP_PTR;
            result->data.ptr_val = (uint64_t)(uintptr_t)from_list;
        } else {
            result->type = ESHKOL_VALUE_NULL;
        }
        return;
    }

    /* Extract predicate pointer (must be a GROUND symbol/string, interned so
     * pointer equality works in unification).  A non-ground head — most often
     * a logic variable, `(make-fact ?rel 'alice 'bob)` — is NOT a predicate:
     * fact_from_datum() treats such a head as an ordinary first argument, and
     * this path must agree or the two `make-fact` spellings would build
     * different facts.  It used to leave `predicate` at 0 and keep arity 2,
     * and a predicate of 0 means "matches any" in the query pre-filter — so
     * the pattern reported a bogus match with an EMPTY substitution, silently
     * dropping the variable the caller asked about. */
    uint64_t predicate = 0;
    bool head_is_predicate = false;
    if (!eshkol_is_logic_var(pred) &&
        (heap_subtype_is(pred, HEAP_SUBTYPE_SYMBOL) ||
         heap_subtype_is(pred, HEAP_SUBTYPE_STRING))) {
        const char* pred_str = (const char*)(uintptr_t)pred->data.ptr_val;
        if (pred_str) {
            predicate = (uint64_t)(uintptr_t)eshkol_intern_predicate(pred_str);
            head_is_predicate = true;
        }
    }

    /* Canonicalize `?`-symbol arguments so every fact carries one term
     * representation; prepend the head when it is not a predicate. */
    int32_t total = arity + (head_is_predicate ? 0 : 1);
    eshkol_tagged_value_t norm_stack[16];
    eshkol_tagged_value_t* norm = NULL;
    if (total > 0) {
        norm = (total <= 16) ? norm_stack
             : (eshkol_tagged_value_t*)arena_allocate_aligned(
                   arena, (size_t)total * sizeof(eshkol_tagged_value_t), 8);
        if (!norm) {
            result->type = ESHKOL_VALUE_NULL;
            return;
        }
        int32_t at = 0;
        if (!head_is_predicate) norm[at++] = fact_arg_from_datum(arena, pred, 0);
        for (int32_t i = 0; i < arity && args; i++)
            norm[at++] = fact_arg_from_datum(arena, &args[i], 0);
        total = at;
    }

    eshkol_fact_t* fact = eshkol_make_fact(arena, predicate,
        norm, (uint32_t)total);

    if (fact) {
        result->type = ESHKOL_VALUE_HEAP_PTR;
        result->data.ptr_val = (uint64_t)fact;
    } else {
        result->type = ESHKOL_VALUE_NULL;
    }
}

/**
 * @brief Tagged-value entry point for eshkol_make_kb(), called from LLVM codegen.
 * Sets @p result to a HEAP_PTR wrapping a new empty knowledge base, or the
 * tagged NULL value on allocation failure.
 */
extern "C" void eshkol_make_kb_tagged(arena_t* arena, eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    eshkol_knowledge_base_t* kb = eshkol_make_kb(arena);
    if (kb) {
        result->type = ESHKOL_VALUE_HEAP_PTR;
        result->data.ptr_val = (uint64_t)kb;
    } else {
        result->type = ESHKOL_VALUE_NULL;
    }
}

/**
 * @brief Tagged-value entry point for eshkol_kb_assert(), called from LLVM codegen.
 *
 * Requires both @p kb_tv and @p fact_tv to be non-NULL tagged HEAP_PTR
 * values; otherwise this is a no-op. Mutates the KB in place (no result
 * parameter, since the Scheme-side operation returns no value).
 */
extern "C" void eshkol_kb_assert_tagged(arena_t* arena,
    const eshkol_tagged_value_t* kb_tv, const eshkol_tagged_value_t* fact_tv) {
    if (!arena || !kb_tv || !fact_tv) return;
    if (!heap_subtype_is(kb_tv, HEAP_SUBTYPE_KNOWLEDGE_BASE)) return;

    eshkol_knowledge_base_t* kb = (eshkol_knowledge_base_t*)kb_tv->data.ptr_val;
    /* Accepts a fact or a `(predicate arg ...)` datum list; anything else is
     * rejected rather than reinterpreted as a fact. */
    const eshkol_fact_t* fact = fact_operand(arena, fact_tv);
    if (!fact) return;

    eshkol_kb_assert(arena, kb, fact);
}

/**
 * @brief Tagged-value entry point for eshkol_kb_query(), called from LLVM codegen.
 *
 * Requires @p kb_tv and @p pattern_tv to be non-NULL tagged HEAP_PTR values
 * (else @p result is set to tagged NULL); otherwise delegates to
 * eshkol_kb_query() with an empty initial substitution and copies the
 * resulting cons-list of matching substitutions into @p result.
 */
extern "C" void eshkol_kb_query_tagged(arena_t* arena,
    const eshkol_tagged_value_t* kb_tv, const eshkol_tagged_value_t* pattern_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !kb_tv || !pattern_tv) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }
    if (!heap_subtype_is(kb_tv, HEAP_SUBTYPE_KNOWLEDGE_BASE)) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    const eshkol_knowledge_base_t* kb = (const eshkol_knowledge_base_t*)kb_tv->data.ptr_val;
    /* The pattern may be a fact or a `(predicate arg ...)` datum list — the
     * documented `(kb-query kb '(parent alice ?child))` spelling. */
    const eshkol_fact_t* pattern = fact_operand(arena, pattern_tv);
    if (!pattern) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    *result = eshkol_kb_query(arena, kb, pattern, NULL);
}

/**
 * @brief Tagged-value entry point for eshkol_kb_query_prefix(), called from LLVM codegen.
 *
 * Same argument validation and empty-initial-substitution behavior as
 * eshkol_kb_query_tagged(), but delegates to eshkol_kb_query_prefix() so
 * @p pattern_tv only needs to match a prefix of each candidate fact's arguments.
 */
extern "C" void eshkol_kb_query_prefix_tagged(arena_t* arena,
    const eshkol_tagged_value_t* kb_tv, const eshkol_tagged_value_t* pattern_tv,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    if (!arena || !kb_tv || !pattern_tv ||
        !heap_subtype_is(kb_tv, HEAP_SUBTYPE_KNOWLEDGE_BASE)) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    const eshkol_knowledge_base_t* kb = (const eshkol_knowledge_base_t*)kb_tv->data.ptr_val;
    const eshkol_fact_t* pattern = fact_operand(arena, pattern_tv);
    if (!pattern) {
        result->type = ESHKOL_VALUE_NULL;
        return;
    }

    *result = eshkol_kb_query_prefix(arena, kb, pattern, NULL);
}

/**
 * @brief Tagged-value entry point for eshkol_make_substitution(), called from LLVM codegen.
 * Creates an empty substitution with a fixed default capacity of 8 bindings
 * (grows automatically via eshkol_extend_subst()); sets @p result to a
 * HEAP_PTR on success or the tagged NULL value on allocation failure.
 */
extern "C" void eshkol_make_substitution_tagged(arena_t* arena,
    eshkol_tagged_value_t* result) {
    if (!result) return;
    memset(result, 0, sizeof(*result));

    eshkol_substitution_t* s = eshkol_make_substitution(arena, 8);
    if (s) {
        result->type = ESHKOL_VALUE_HEAP_PTR;
        result->data.ptr_val = (uint64_t)s;
    } else {
        result->type = ESHKOL_VALUE_NULL;
    }
}

/* ===== Display ===== */

/**
 * @brief Print a logic variable's name, e.g. `?x`.
 * Falls back to `?_<id>` if @p var_id has no registered name.
 * @param file Destination FILE*, or NULL to write to stdout.
 */
extern "C" void eshkol_display_logic_var(uint64_t var_id, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    const char* name = eshkol_logic_var_name(var_id);
    if (name) {
        fprintf(f, "%s", name);
    } else {
        fprintf(f, "?_%llu", (unsigned long long)var_id);
    }
}

/* Forward declaration for recursive display */
extern "C" void eshkol_display_value_opts(const eshkol_tagged_value_t* value,
                                           eshkol_display_opts_t* opts);
extern "C" void eshkol_display_fact(const eshkol_fact_t* fact, void* file);

/* One term formatter for the whole logic surface: substitutions, facts and
 * the sub-lists inside them all print through eshkol_display_logic_term(),
 * so a bound value reads the same wherever it appears.  Before this, a
 * compound binding printed as an opaque `#<heap:0>`. */
static void eshkol_display_logic_term(const eshkol_tagged_value_t* t, void* file);

/** @brief Print a cons chain as `(a b c)` (or `(a . b)` when improper),
 *         so a variable bound to a sub-term reads back as the list it
 *         came from. */
static void eshkol_display_logic_list(const eshkol_tagged_value_t* tv, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    fprintf(f, "(");
    const eshkol_tagged_value_t* cur = tv;
    const eshkol_tagged_value_t* car = NULL;
    const eshkol_tagged_value_t* cdr = NULL;
    bool first = true;
    int guard = 0;
    while (cons_parts(cur, &car, &cdr) && guard++ < 4096) {
        if (!first) fprintf(f, " ");
        first = false;
        eshkol_display_logic_term(car, file);
        cur = cdr;
    }
    if (cur && cur->type != ESHKOL_VALUE_NULL) {
        fprintf(f, " . ");
        eshkol_display_logic_term(cur, file);
    }
    fprintf(f, ")");
}

/** @brief Print one term of the logic surface (a substitution binding, a fact
 *         argument, or a list element). */
static void eshkol_display_logic_term(const eshkol_tagged_value_t* t, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!t) { fprintf(f, "()"); return; }
    switch (t->type) {
        case ESHKOL_VALUE_INT64:
            fprintf(f, "%lld", (long long)t->data.int_val);
            break;
        case ESHKOL_VALUE_DOUBLE:
            eshkol_fprint_double(f, t->data.double_val);
            break;
        case ESHKOL_VALUE_BOOL:
            fprintf(f, "%s", t->data.int_val ? "#t" : "#f");
            break;
        case ESHKOL_VALUE_LOGIC_VAR:
            eshkol_display_logic_var(t->data.int_val, file);
            break;
        case ESHKOL_VALUE_NULL:
            fprintf(f, "()");
            break;
        case ESHKOL_VALUE_HEAP_PTR:
            if (t->data.ptr_val) {
                eshkol_object_header_active_t* header = ESHKOL_GET_HEADER((void*)t->data.ptr_val);
                if (header->subtype == HEAP_SUBTYPE_SYMBOL ||
                    header->subtype == HEAP_SUBTYPE_STRING) {
                    /* `display` semantics: a bound string shows its text, the
                     * same as `(display "math")`.  Printing `#<heap:1>` made
                     * every string binding in a substitution indistinguishable
                     * — `(kb-query kb (make-fact "likes" "alice" ?x))` read
                     * back as two identical `{?x -> #<heap:1>}` entries. */
                    fprintf(f, "%s", (const char*)(uintptr_t)t->data.ptr_val);
                } else if (header->subtype == HEAP_SUBTYPE_FACT) {
                    eshkol_display_fact(
                        (const eshkol_fact_t*)(uintptr_t)t->data.ptr_val, file);
                } else if (header->subtype == HEAP_SUBTYPE_CONS) {
                    eshkol_display_logic_list(t, file);
                } else {
                    fprintf(f, "#<heap:%d>", header->subtype);
                }
            } else {
                fprintf(f, "()");
            }
            break;
        default:
            fprintf(f, "#<type:%d>", t->type);
            break;
    }
}

/**
 * @brief Print a substitution as `{var -> term, var -> term, ...}` (or `{}` if @p s is NULL).
 * Each bound term is formatted by eshkol_display_logic_term().
 * @param file Destination FILE*, or NULL to write to stdout.
 */
static void eshkol_display_hamt_entries(
    const eshkol_subst_hamt_node_t* node, void* file, bool* first) {
    if (!node) return;
    FILE* f = file ? (FILE*)file : stdout;
    if (node->bitmap == 0) {
        for (uint32_t i = 0; i < node->count; i++) {
            if (!*first) fprintf(f, ", ");
            *first = false;
            const char* name = eshkol_logic_var_name(node->leaf_ids[i]);
            if (name) fprintf(f, "%s", name);
            else fprintf(f, "?_%llu", (unsigned long long)node->leaf_ids[i]);
            fprintf(f, " -> ");
            eshkol_display_logic_term(&node->leaf_terms[i], file);
        }
        return;
    }
    for (uint32_t i = 0; i < node->count; i++) {
        eshkol_display_hamt_entries(node->children[i], file, first);
    }
}

extern "C" void eshkol_display_substitution(const eshkol_substitution_t* s, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!s) {
        fprintf(f, "{}");
        return;
    }

    fprintf(f, "{");
    if (s->hamt_root) {
        bool first = true;
        eshkol_display_hamt_entries(s->hamt_root, file, &first);
    } else {
        const uint64_t* ids = SUBST_VAR_IDS(s);
        const eshkol_tagged_value_t* terms = SUBST_TERMS(s);

        for (uint32_t i = 0; i < s->num_bindings; i++) {
            if (i > 0) fprintf(f, ", ");
            const char* name = eshkol_logic_var_name(ids[i]);
            if (name) {
                fprintf(f, "%s", name);
            } else {
                fprintf(f, "?_%llu", (unsigned long long)ids[i]);
            }
            fprintf(f, " -> ");
            eshkol_display_logic_term(&terms[i], file);
        }
    }

    fprintf(f, "}");
}

/* ===== Rules (HEAP_SUBTYPE_RULE = 14) ===== */

extern "C" eshkol_rule_t* eshkol_make_rule(arena_t* arena,
    eshkol_fact_t* head,
    eshkol_fact_t* const* body,
    uint32_t num_body,
    const eshkol_tagged_value_t* guard,
    double weight,
    double confidence,
    uint32_t flags,
    const char* name) {
    if (!arena || !head) {
        eshkol_error("eshkol_make_rule: arena and head must be non-NULL");
        return NULL;
    }
    if (num_body > 0 && !body) {
        eshkol_error("eshkol_make_rule: non-empty body (%u goals) requires non-NULL body array",
                     num_body);
        return NULL;
    }

    eshkol_rule_t* rule = (eshkol_rule_t*)arena_allocate_with_header(
        arena, sizeof(eshkol_rule_t), HEAP_SUBTYPE_RULE, 0);
    if (!rule) return NULL;
    memset(rule, 0, sizeof(*rule));

    rule->head = head;
    rule->num_body = num_body;
    rule->flags = flags;
    rule->weight = weight;
    rule->confidence = confidence;

    if (guard) {
        rule->guard = *guard;
    } else {
        rule->guard.type = ESHKOL_VALUE_NULL;
    }

    if (num_body > 0) {
        rule->body = (eshkol_fact_t**)arena_allocate_aligned(
            arena, (size_t)num_body * sizeof(eshkol_fact_t*), 8);
        if (!rule->body) return NULL;
        memcpy(rule->body, body, (size_t)num_body * sizeof(eshkol_fact_t*));
    } else {
        rule->body = NULL;
    }

    if (name) {
        size_t len = strlen(name);
        char* copy = (char*)arena_allocate_aligned(arena, len + 1, 1);
        if (!copy) return NULL;
        memcpy(copy, name, len + 1);
        rule->name = copy;
    } else {
        rule->name = NULL;
    }

    return rule;
}

static eshkol_tagged_value_t make_cons_cell(arena_t* arena,
    const eshkol_tagged_value_t& car_val, const eshkol_tagged_value_t& cdr_val) {
    eshkol_tagged_value_t cell_tv;
    memset(&cell_tv, 0, sizeof(cell_tv));
    cell_tv.type = ESHKOL_VALUE_NULL;
    void* mem = arena_allocate_with_header(arena, 2 * sizeof(eshkol_tagged_value_t),
                                           HEAP_SUBTYPE_CONS, 0);
    if (!mem) return cell_tv;
    auto* cells = (eshkol_tagged_value_t*)mem;
    cells[0] = car_val;
    cells[1] = cdr_val;
    cell_tv.type = ESHKOL_VALUE_HEAP_PTR;
    cell_tv.data.ptr_val = (uint64_t)(uintptr_t)mem;
    return cell_tv;
}

static eshkol_tagged_value_t rule_join_body(arena_t* arena,
    const eshkol_rule_t* rule,
    const eshkol_knowledge_base_t* kb,
    uint32_t body_idx,
    const eshkol_substitution_t* current_subst,
    eshkol_tagged_value_t acc_head) {
    if (body_idx >= rule->num_body) {
        eshkol_tagged_value_t head_tv;
        memset(&head_tv, 0, sizeof(head_tv));
        head_tv.type = ESHKOL_VALUE_HEAP_PTR;
        head_tv.data.ptr_val = (uint64_t)(uintptr_t)rule->head;
        eshkol_tagged_value_t inst = eshkol_walk_deep(arena, &head_tv, current_subst);
        return make_cons_cell(arena, inst, acc_head);
    }

    eshkol_tagged_value_t matches = eshkol_kb_query(arena, kb, rule->body[body_idx], current_subst);
    /* Collect matches to iterate in reverse so prepending preserves KB order */
    std::vector<const eshkol_substitution_t*> substs;
    eshkol_tagged_value_t cur = matches;
    while (cur.type == ESHKOL_VALUE_HEAP_PTR && cur.data.ptr_val != 0) {
        auto* cell = (const eshkol_tagged_value_t*)(uintptr_t)cur.data.ptr_val;
        if (cell[0].type == ESHKOL_VALUE_HEAP_PTR && cell[0].data.ptr_val != 0) {
            substs.push_back((const eshkol_substitution_t*)(uintptr_t)cell[0].data.ptr_val);
        }
        cur = cell[1];
    }

    for (size_t i = substs.size(); i-- > 0; ) {
        acc_head = rule_join_body(arena, rule, kb, body_idx + 1, substs[i], acc_head);
    }
    return acc_head;
}

extern "C" eshkol_tagged_value_t eshkol_rule_apply(arena_t* arena,
    const eshkol_rule_t* rule,
    const eshkol_knowledge_base_t* kb,
    const eshkol_substitution_t* initial_subst) {
    eshkol_tagged_value_t null_val;
    memset(&null_val, 0, sizeof(null_val));
    null_val.type = ESHKOL_VALUE_NULL;
    if (!arena || !rule || !rule->head || !kb) return null_val;

    const eshkol_substitution_t* base = initial_subst;
    if (!base) {
        base = eshkol_make_substitution(arena, SUBST_INLINE_MAX);
        if (!base) return null_val;
    }
    return rule_join_body(arena, rule, kb, 0, base, null_val);
}

extern "C" void eshkol_display_rule(const eshkol_rule_t* r, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!r) {
        fprintf(f, "(rule)");
        return;
    }
    fprintf(f, "(rule ");
    if (r->name) fprintf(f, "[%s] ", r->name);
    eshkol_display_fact(r->head, file);
    if (r->num_body > 0) {
        fprintf(f, " :- ");
        for (uint32_t i = 0; i < r->num_body; i++) {
            if (i > 0) fprintf(f, ", ");
            eshkol_display_fact(r->body[i], file);
        }
    }
    fprintf(f, ")");
}

/**
 * @brief Print a fact as `(predicate arg1 arg2 ...)`.
 *
 * Prints `(fact)` if @p fact is NULL.  A fact with an unset (0) predicate is
 * one built from a datum list with no ground head — `'(1 2 3)`, `'(?x b)` —
 * so it prints as the plain list `(1 2 3)` it came from, with no predicate
 * slot.  Arguments are formatted by eshkol_display_logic_term().
 * @param file Destination FILE*, or NULL to write to stdout.
 */
extern "C" void eshkol_display_fact(const eshkol_fact_t* fact, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!fact) {
        fprintf(f, "(fact)");
        return;
    }

    fprintf(f, "(");
    if (fact->predicate) {
        fprintf(f, "%s", (const char*)fact->predicate);
    }

    const eshkol_tagged_value_t* args = FACT_ARGS(fact);
    for (uint32_t i = 0; i < fact->arity; i++) {
        if (i > 0 || fact->predicate) fprintf(f, " ");
        eshkol_display_logic_term(&args[i], file);
    }

    fprintf(f, ")");
}

/**
 * @brief Print a short human-readable summary of a knowledge base.
 * Writes `#<knowledge-base: empty>` if @p kb is NULL, otherwise
 * `#<knowledge-base: N facts>`.
 * @param file Destination FILE*, or NULL to write to stdout.
 */
extern "C" void eshkol_display_kb(const eshkol_knowledge_base_t* kb, void* file) {
    FILE* f = file ? (FILE*)file : stdout;
    if (!kb) {
        fprintf(f, "#<knowledge-base: empty>");
        return;
    }
    fprintf(f, "#<knowledge-base: %u facts>", kb->num_facts);
}
