#include "../core/ascription_tags.h"
#include <eshkol/builtin_libraries.h>
#include <eshkol/core/reader_limits.h>
#include <eshkol/core/stack_guard.h>
#include <eshkol/module_resolver.h>
#include <eshkol/frontend/feature_identifiers.h>
#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
#ifndef ESHKOL_VM_EXTERNAL_MODULE_PACK
#include "vm_embedded_modules.h"
#endif
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
/* The browser pack is loaded by the product page/Node harness before VM
 * startup. Returning an Emscripten-owned UTF-8 copy keeps the VM loader's
 * normal source-copy path and avoids adding the pack to linear memory. */
EM_JS(char*, vm_external_module_source, (const char* path), {
    var name = UTF8ToString(path);
    var pack = Module['eshkolModulePack'];
    if (!pack || !Object.prototype.hasOwnProperty.call(pack, name) || typeof pack[name] !== 'string') return 0;
    return stringToNewUTF8(pack[name]);
});
#else
static char* vm_external_module_source(const char* path) {
    (void)path;
    return NULL;
}
#endif
#endif
#include "vm_browser_files.c"
#include <stdarg.h>

/* ── Identifier storage ───────────────────────────────────────────────────
 * The compiler's name tables (exports, imports, aliases, redefinitions,
 * forward references, layouts, boxed names) hold identifiers of any length:
 * each entry points at one interned copy in this pool, so equal spellings
 * share one copy while a compilation is running.
 *
 * Ownership. The pool belongs to the compiler's registries, which are
 * process-wide: every VM in the process -- the CLI, a REPL session, each
 * embedded instance -- compiles through them. The pool and the registries
 * that can outlive one compilation therefore use the process allocator
 * (vm_process_realloc), never an embedded instance's budgeted one, so an
 * instance's teardown can never free a name another instance still uses.
 *
 * Lifetime. A name is kept while a registry entry refers to it. Compilation
 * runs in compiler sections (vm_compile_section_enter/leave): compiling a
 * program, an ESKB unit, a REPL input, a REPL session's prelude, or one
 * `eval`. When the outermost section ends, nothing but the registries can
 * refer to a pool name -- every other holder is a local of the section that
 * just returned -- so vm_names_reclaim() frees each name no registry entry
 * refers to. The pool is bounded by the names the registries hold (plus the
 * slack that sets how often it is swept), not by every identifier the
 * process has ever compiled: a loop that evals fresh identifiers does not
 * grow it.
 *
 * Threads. The compiler's state is shared by the whole process, so a section
 * holds one process-wide lock; sections nest on the thread that holds it, and
 * a second thread that compiles waits for the first to finish. Running
 * compiled code needs no section: an `eval` performed by a running program is
 * a section of its own, and parallel workers never compile. */
static char** g_vm_names;
static size_t g_vm_names_cap;
static size_t g_vm_names_count;
static size_t g_vm_names_kept_at_last_sweep;

#ifndef ESHKOL_VM_WASM
#include <pthread.h>
static pthread_mutex_t g_vm_compile_lock = PTHREAD_MUTEX_INITIALIZER;
#endif
/* The nesting depth is per thread. ESHKOL_RUNTIME_THREAD_LOCAL is the
 * project's spelling (inc/eshkol/eshkol.h): _Thread_local on C compilers,
 * __declspec(thread) on MSVC, thread_local in C++. The VM is not built on
 * native Windows (a stub stands in there), but the spelling stays portable
 * so the Windows lane cannot be the thing that discovers it. */
static ESHKOL_RUNTIME_THREAD_LOCAL int t_vm_compile_depth;

static void vm_names_reclaim(void);

/* Sweep thresholds exist to amortize the sweep, and they also hide a root
 * the sweep does not know about until a run interns 1024 names and doubles.
 * ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS (or a build that defines
 * ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS=1) drops both thresholds to zero, so
 * every section end sweeps and a missing root is a use-after-free the first
 * time it is read. The sanitizer gate runs with it set. */
static int vm_names_sweep_always(void) {
#if defined(ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS) && ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS
    return 1;
#else
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS");
        cached = (v && *v && strcmp(v, "0") != 0) ? 1 : 0;
    }
    return cached;
#endif
}

/** @brief Begin a compiler section on this thread (nestable). */
static void vm_compile_section_enter(void) {
#ifndef ESHKOL_VM_WASM
    if (t_vm_compile_depth == 0) pthread_mutex_lock(&g_vm_compile_lock);
#endif
    ++t_vm_compile_depth;
}

/** @brief End a compiler section. When the outermost one ends and
 *         @p reclaim is set, names no registry refers to are freed. */
static void vm_compile_section_leave(int reclaim) {
    if (t_vm_compile_depth <= 0) return;
    if (--t_vm_compile_depth > 0) return;
    if (reclaim) vm_names_reclaim();
#ifndef ESHKOL_VM_WASM
    pthread_mutex_unlock(&g_vm_compile_lock);
#endif
}

/** @brief End every section this thread has open, however deeply nested.
 *
 * A fatal compile-time error does not return through the enters that are on
 * the stack: it longjmps to the REPL's recovery point (g_repl_jmp), so the
 * depth is whatever it had reached and the lock would stay held, deadlocking
 * the next compile on any thread. The recovery point calls this instead of
 * one leave. Nothing is swept here: the registries are rolled back right
 * after, and a sweep is cheaper to postpone than to get wrong. */
static void vm_compile_section_abort(void) {
    if (t_vm_compile_depth <= 0) return;
    t_vm_compile_depth = 0;
#ifndef ESHKOL_VM_WASM
    pthread_mutex_unlock(&g_vm_compile_lock);
#endif
}

static size_t vm_name_hash(const char* s) {
    size_t h = 1469598103934665603u;
    for (; *s; ++s) h = (h ^ (unsigned char)*s) * 1099511628211u;
    return h;
}

/** @brief Rebuild the pool's table at @p cap slots from the names in it. */
static int vm_names_rehash(size_t cap) {
    char** grown = (char**)vm_process_realloc(NULL, cap * sizeof(char*));
    if (!grown) return 0;
    memset(grown, 0, cap * sizeof(char*));
    for (size_t i = 0; i < g_vm_names_cap; ++i) {
        if (!g_vm_names[i]) continue;
        size_t at = vm_name_hash(g_vm_names[i]) & (cap - 1);
        while (grown[at]) at = (at + 1) & (cap - 1);
        grown[at] = g_vm_names[i];
    }
    vm_process_free(g_vm_names);
    g_vm_names = grown;
    g_vm_names_cap = cap;
    return 1;
}

/** @brief The interned copy of @p name ("" when memory runs out). Called
 *         from inside a compiler section; it takes the section itself, so a
 *         caller outside one is still serialized with every compilation. */
static const char* vm_name_keep(const char* name) {
    if (!name) return "";
    const char* kept = "";
    vm_compile_section_enter();
    if (g_vm_names_count * 2 >= g_vm_names_cap &&
        !vm_names_rehash(g_vm_names_cap ? g_vm_names_cap * 2 : 1024))
        goto done;
    size_t at = vm_name_hash(name) & (g_vm_names_cap - 1);
    while (g_vm_names[at]) {
        if (strcmp(g_vm_names[at], name) == 0) { kept = g_vm_names[at]; goto done; }
        at = (at + 1) & (g_vm_names_cap - 1);
    }
    size_t len = strlen(name);
    char* copy = (char*)vm_process_realloc(NULL, len + 1);
    if (!copy) goto done;
    memcpy(copy, name, len + 1);
    g_vm_names[at] = copy;
    g_vm_names_count++;
    kept = copy;
done:
    vm_compile_section_leave(0);
    return kept;
}

/** @brief The pool slot holding exactly @p name's copy, or -1. */
static long vm_names_slot_of(const char* name) {
    if (!name || !g_vm_names_cap) return -1;
    size_t at = vm_name_hash(name) & (g_vm_names_cap - 1);
    while (g_vm_names[at]) {
        if (g_vm_names[at] == name) return (long)at;
        at = (at + 1) & (g_vm_names_cap - 1);
    }
    return -1;
}

/** @brief The interned copy of a formatted name, of any length. */
static const char* vm_name_keepf(const char* fmt, ...) {
    va_list args, sizing;
    va_start(args, fmt);
    va_copy(sizing, args);
    int n = vsnprintf(NULL, 0, fmt, sizing);
    va_end(sizing);
    char* text = (char*)malloc(n > 0 ? (size_t)n + 1 : 1);
    if (!text) { va_end(args); return ""; }
    if (n > 0) vsnprintf(text, (size_t)n + 1, fmt, args);
    else text[0] = '\0';
    va_end(args);
    const char* kept = vm_name_keep(text);
    free(text);
    return kept;
}
static int vm_reject_type_violations(const char* source, const char* source_name);
static void compile_expr_impl(FuncChunk* c, Node* node, int tail);
static void compile_form_match(FuncChunk* c, Node* form, int tail);
static void compile_expr(FuncChunk* c, Node* node, int tail);
static Node** vm_collect_body_nodes(Node* node, int body_start, int* out_n);

/* Template-origin value references carry the definition's lexical frame.
 * Alpha-renamed binders and substituted arguments create/copy their own nodes,
 * so they retain local/caller resolution instead of inheriting this context. */
static void vm_macro_capture_values(Node* node, FuncChunk* owner, int context) {
    if (!node) return;
    node->macro_value_owner = -1;
    node->macro_value_slot = -1;
    if (node->type == N_SYMBOL) {
        for (FuncChunk* frame = owner; frame; frame = frame->enclosing) {
            int found = 0;
            for (int i = frame->n_locals - 1; i >= 0; --i) {
                if (frame->locals[i].compiler_temporary || strcmp(frame->locals[i].name, node->symbol) != 0) continue;
                if (frame->enclosing || frame->locals[i].depth != 0) {
                    node->macro_value_owner = frame->binding_env_id;
                    node->macro_value_slot = frame->locals[i].slot;
                }
                found = 1;
                break;
            }
            if (found) break;
        }
    }
    node->macro_value_context = context;
    for (int i = 0; i < node->n_children; ++i)
        vm_macro_capture_values(node->children[i], owner, context);
}

static void vm_macro_capture_definition(VmMacro* macro, FuncChunk* owner) {
    int context = ++g_macro_value_context_serial;
    for (int i = 0; i < macro->n_rules; ++i)
        vm_macro_capture_values((Node*)macro->rules[i].template_node, owner, context);
}

static EshkolTagSet vm_ascription_tags(Node* type) {
    if (!type) return 0;
    if (type->type == N_SYMBOL) return eshkol_ground_type_tags(type->symbol);
    if (type->type != N_LIST || type->n_children < 2 || type->children[0]->type != N_SYMBOL) return 0;
    const char* head = type->children[0]->symbol;
    if (eshkol_type_spelling_equal(head, "+") && type->n_children == 3)
        return vm_ascription_tags(type->children[1]) | vm_ascription_tags(type->children[2]);
    if (eshkol_type_spelling_equal(head, "refine")) return vm_ascription_tags(type->children[1]);
    if (eshkol_type_spelling_equal(head, "forall")) return vm_ascription_tags(type->children[type->n_children - 1]);
    if (eshkol_type_spelling_equal(head, "pi") || eshkol_type_spelling_equal(head, "->"))
        return eshkol_ground_type_tags("procedure");
    if (eshkol_type_spelling_equal(head, "sigma") || eshkol_type_spelling_equal(head, "*"))
        return eshkol_ground_type_tags("pair");
    return eshkol_ground_type_tags(head);
}

static int resolve_macro_local(FuncChunk* c, const Node* identifier) {
    int owner = identifier->macro_value_owner;
    /* A still-colored identifier is bound by a binder of its own expansion
     * (vm_resolve_colored_identifier uncolored every other one): only a
     * local of exactly that spelling can be it. */
    if (!owner || eshkol_syntax_is_colored(identifier->symbol))
        return resolve_local(c, identifier->symbol);
    if (owner == c->binding_env_id) return identifier->macro_value_slot;
    if (owner < 0 && !c->enclosing)
        for (int i = c->n_locals - 1; i >= 0; --i)
            if (!c->locals[i].compiler_temporary && c->locals[i].depth == 0 &&
                strcmp(c->locals[i].name, identifier->symbol) == 0)
                return c->locals[i].slot;
    return -1;
}

static const char* vm_macro_capture_name(const Node* identifier, char* buffer,
                                         size_t size) {
    if (!identifier->macro_value_owner) return identifier->symbol;
    snprintf(buffer, size, "__macro_value_%d_%s",
             identifier->macro_value_context, identifier->symbol);
    return buffer;
}

static int vm_register_hardware_layout(Node* node, int allow_redefine);

/** @brief Make every top-level `define-syntax` and `define-layout` of a unit
 *         visible to the whole unit before any form is compiled, as the native
 *         expander/Pass-0 does: a procedure body may use a macro or layout
 *         defined further down. Each form registers again where it stands, so
 *         a later redefinition still takes effect from its own position. */
static void vm_preregister_unit_syntax(FuncChunk* unit, Node** forms, int n) {
    for (int i = 0; i < n; ++i) {
        Node* form = forms[i];
        if (!form || form->type != N_LIST || form->n_children < 2)
            continue;
        if (form->n_children == 3 && is_sym(form->children[0], "define-syntax")) {
            if (vm_macro_define_syntax((const MacroNode*)form)) {
                vm_macro_capture_definition(&g_macros[g_n_macros - 1], unit);
                vm_macro_seal(&g_macros[g_n_macros - 1]);
            }
        } else if (is_sym(form->children[0], "define-layout")) {
            vm_register_hardware_layout(form, 1);
        }
    }
}

/** @brief vm_preregister_unit_syntax() for a driver that compiles form by
 *         form: parses @p source into throw-away forms just to register its
 *         top-level macros (the registry keeps its own copies). */
static void vm_prescan_unit_syntax(FuncChunk* unit, const char* source) {
    if (!source) return;
    const char* saved_src = src_ptr;
    src_ptr = source;
    for (;;) {
        skip_ws();
        if (!*src_ptr) break;
        Node* expr = parse_sexp();
        if (!expr) break;
        vm_preregister_unit_syntax(unit, &expr, 1);
        free_node(expr);
    }
    src_ptr = saved_src;
}

/* ── The shared renaming rule, VM side (ADR-0026) ────────────────────────
 * An identifier a template introduced arrives colored. If a binder of its own
 * expansion bound it, a local of exactly that spelling is in scope. Otherwise
 * it is free in its template: it keeps its definition-site annotation
 * (macro_value_owner/slot, captured when the macro was defined) and takes its
 * uncolored spelling, so every later lookup -- definition-site local,
 * top-level binding, builtin -- sees the name the template wrote and never a
 * caller's local of that spelling. */

/** @brief The innermost local spelled exactly @p name in @p c or an
 *         enclosing chunk, or NULL. */
static const Local* vm_find_exact_local(FuncChunk* c, const char* name, FuncChunk** where) {
    for (FuncChunk* p = c; p; p = p->enclosing) {
        for (int i = p->n_locals - 1; i >= 0; --i) {
            if (!p->locals[i].compiler_temporary && strcmp(p->locals[i].name, name) == 0) {
                if (where) *where = p;
                return &p->locals[i];
            }
        }
    }
    return NULL;
}

static void vm_resolve_colored_identifier(FuncChunk* c, Node* identifier) {
    if (!identifier || identifier->type != N_SYMBOL ||
        !eshkol_syntax_is_colored(identifier->symbol))
        return;
    if (vm_find_exact_local(c, identifier->symbol, NULL)) return;
    identifier->symbol[eshkol_syntax_base_length(identifier->symbol)] = '\0';
    /* A free template identifier with no captured definition-site binding
     * denotes a top-level binding, never a caller's local. */
    if (!identifier->macro_value_owner) identifier->macro_value_owner = -1;
}

/** @brief True if a lexical binding newer than @p macro binds the keyword
 *         @p head: `(let ((m ...)) (m ...))` calls the local. Top-level
 *         definitions do not shadow syntax on either engine. */
static int vm_macro_shadowed(FuncChunk* c, const Node* head, const VmMacro* macro) {
    FuncChunk* where = NULL;
    const Local* local = vm_find_exact_local(c, head->symbol, &where);
    if (!local) return 0;
    const int lexical = where->enclosing != NULL || local->depth != 0;
    return lexical && local->serial > macro->serial;
}

static int vm_is_definition_form(Node* node) {
    return node && node->type == N_LIST && node->n_children >= 3 &&
           node->children[0]->type == N_SYMBOL &&
           (eshkol_syntax_base_is(node->children[0]->symbol, "define") ||
            eshkol_syntax_base_is(node->children[0]->symbol, "define-values"));
}
static int vm_head_user_rebound(FuncChunk* c, const Node* identifier);

/* A body sequence at the top level of a program -- the forms of a top-level
 * `begin` or `with-region` -- whose definitions are top-level definitions
 * (R7RS 5.1: a top-level `begin`'s forms are spliced into the program).
 *
 * A top-level definition binds a fresh stack slot and leaves it in place, so
 * it is never popped; a non-definition's value is popped unless it is the
 * last form. The sequence always ends with exactly one value on top: the
 * last form's value, or VOID when the last form is a definition. When the
 * body introduced slots, that value sits above them where the top-level
 * driver (eshkol_vm.c), which pops nothing after a form that added locals,
 * would leave it to shift every later slot, so the caller must drop it with
 * vm_end_toplevel_sequence() once it has used it. Popping after a definition
 * used to discard the slot the definition had just bound: after
 * (begin (define tt 5) 1), tt read the value 1. */
static void vm_compile_toplevel_sequence(FuncChunk* c, Node* node, int start) {
    for (int i = start; i < node->n_children; i++) {
        int is_last = (i == node->n_children - 1);
        int locals_before = c->n_locals;
        compile_expr(c, node->children[i], 0);
        /* A form that bound top-level slots -- a definition, or a nested
         * top-level begin / with-region / macro expansion holding one (whose
         * own value vm_end_toplevel_sequence already dropped) -- leaves no
         * value above its slots. Decided by the slots it bound, not by its
         * spelling, so every splicing form nests. */
        int is_def = c->n_locals > locals_before;
        if (is_def) chunk_emit(c, OP_GLOBAL_MARK, c->n_locals);
        if (is_last) {
            if (is_def) chunk_emit(c, OP_VOID, 0);
        } else if (!is_def) {
            chunk_emit(c, OP_POP, 0);
        }
    }
}

/* Commit the binding slots a top-level form established since
 * @p locals_before. A form that runs a file's worth of definitions (a module
 * or library body) commits after each of them, so its later forms see the
 * earlier bindings as store, exactly as the forms of the main program do. */
static void vm_commit_toplevel_bindings(FuncChunk* c, int locals_before) {
    if (c->enclosing == NULL && c->scope_depth == 0 && c->n_locals > locals_before)
        chunk_emit(c, OP_GLOBAL_MARK, c->n_locals);
}

static void vm_end_toplevel_sequence(FuncChunk* c, int locals_before) {
    if (c->n_locals > locals_before) chunk_emit(c, OP_POP, 0);
}

static int vm_at_top_level(const FuncChunk* c) {
    return c->enclosing == NULL && c->scope_depth == 0;
}

static int vm_tail_call_allowed(FuncChunk* c, Node* head, int tail) {
    if (!tail) return 0;
    if (c->guard_self_tail_only &&
        (!c->function_name || !head || head->type != N_SYMBOL ||
         strcmp(head->symbol, c->function_name) != 0)) return 0;
    return 1;
}

static int vm_guard_expr_cannot_raise(FuncChunk* c, const Node* node) {
    static const char* const safe_calls[] = {
        "eq?", "eqv?", "equal?",
        "not", "boolean?", "symbol?", "number?", "integer?", "real?",
        "zero?", "positive?", "negative?", "cons", "list"
    };
    if (!node || node->type != N_LIST) return 1;
    if (node->n_children == 0 || node->children[0]->type != N_SYMBOL) return 0;
    const char* name = node->children[0]->symbol;
    if (strcmp(name, "quote") == 0) return 1;
    if (vm_head_user_rebound(c, node->children[0])) return 0;
    int safe = 0;
    for (size_t i = 0; i < sizeof(safe_calls) / sizeof(safe_calls[0]); i++) {
        if (strcmp(name, safe_calls[i]) == 0) { safe = 1; break; }
    }
    if (!safe) return 0;
    for (int i = 1; i < node->n_children; i++) {
        if (!vm_guard_expr_cannot_raise(c, node->children[i])) return 0;
    }
    return 1;
}

static int vm_guard_is_collapsible(FuncChunk* c, Node* clause_list) {
    if (!clause_list || clause_list->type != N_LIST || clause_list->n_children < 2)
        return 0;
    int catch_all = 0;
    for (int i = 1; i < clause_list->n_children; i++) {
        Node* clause = clause_list->children[i];
        if (!clause || clause->type != N_LIST || clause->n_children < 1) return 0;
        Node* test = clause->children[0];
        int is_else = test->type == N_SYMBOL && eshkol_syntax_base_is(test->symbol, "else");
        int is_true = test->type == N_BOOL && test->numval != 0;
        if (is_else || is_true) catch_all = 1;
        if (!is_else && !vm_guard_expr_cannot_raise(c, test)) return 0;
        if (clause->n_children == 3 && clause->children[1]->type == N_SYMBOL &&
            eshkol_syntax_base_is(clause->children[1]->symbol, "=>"))
            return 0;
        for (int j = 1; j < clause->n_children; j++) {
            if (!vm_guard_expr_cannot_raise(c, clause->children[j])) return 0;
        }
    }
    return catch_all;
}

/* Element count above which a `#(...)` / `(vector ...)` literal is built by
 * allocate-then-fill (constant operand-stack depth) instead of by pushing every
 * element and running OP_VEC_CREATE. Below it the direct form is emitted, which
 * is one instruction per element and comfortably inside the operand stack;
 * above it the literal's size must not be limited by the stack, so the fill
 * form is used. */
#ifndef VM_VEC_LITERAL_STACK_CHUNK
#define VM_VEC_LITERAL_STACK_CHUNK 256
#endif

/* Native reader numeric vector literals answer both vector? and tensor?. Keep
 * the VM's VAL_VECTOR representation so the full vector API stays available,
 * and mark only reader-origin, rectangular numeric trees. Constructed vectors
 * and quoted data do not pass through this test. */
static int vm_numeric_reader_leaf(const Node* node) {
    return node && node->type == N_NUMBER && !node->is_char && !node->is_bignum;
}

static int vm_reader_vector_node(const Node* node) {
    return node && node->type == N_LIST && node->is_vector &&
           node->n_children > 0 && is_sym(node->children[0], "vector");
}

static int vm_same_numeric_reader_shape(const Node* a, const Node* b) {
    if (vm_numeric_reader_leaf(a) && vm_numeric_reader_leaf(b)) return 1;
    if (!vm_reader_vector_node(a) || !vm_reader_vector_node(b) ||
        a->n_children != b->n_children) return 0;
    for (int i = 1; i < a->n_children; i++)
        if (!vm_same_numeric_reader_shape(a->children[i], b->children[i])) return 0;
    return 1;
}

static int vm_numeric_reader_vector(const Node* node) {
    if (!vm_reader_vector_node(node)) return 0;
    if (node->n_children == 1) return 1; /* empty numeric tensor literal */

    const Node* first = node->children[1];
    int children_are_vectors = vm_reader_vector_node(first);
    if (!children_are_vectors && !vm_numeric_reader_leaf(first)) return 0;
    for (int i = 1; i < node->n_children; i++) {
        const Node* child = node->children[i];
        if (children_are_vectors) {
            if (!vm_reader_vector_node(child) || !vm_numeric_reader_vector(child) ||
                !vm_same_numeric_reader_shape(first, child)) return 0;
        } else if (!vm_numeric_reader_leaf(child)) {
            return 0;
        }
    }
    return 1;
}

/**
 * @brief Compile node->children[first..last] as a sequence of operands left
 *        on the stack, registering each pushed result as an anonymous local
 *        so that c->n_locals keeps tracking the true compile-time stack depth
 *        above fp.
 *
 * Binding forms (let, let-star, letrec) allocate their local stack slots
 * from c->n_locals. Inline opcode forms (arithmetic, comparisons, vector-ref)
 * push operand values onto the stack without registering them; if a later
 * operand is itself a binding form it would then allocate slots that alias an
 * earlier operand still sitting on the stack, silently corrupting the result
 * (the "sibling-let corruption" defect: (+ (let ...) (let ...)) -> wrong sum).
 * The generic function-call path already tracks operands this way via
 * __call_arg__ locals; this helper applies the same invariant to the inline
 * opcode forms. The caller emits the combining opcode (which consumes the
 * operands) and then restores c->n_locals to its saved entry value.
 */
/* OP_TAIL_CALL_POPN carries both pieces of information in its one operand.
 * Local scopes are bounded by MAX_LOCALS and calls by the 16-bit bytecode
 * operand, so this remains lossless for the VM ISA. */
#define VM_PACK_TAIL_CALL_POPN(local_count, argc) \
    ((((int32_t)(local_count)) << 16) | ((int32_t)(argc) & 0xFFFF))

/* Defined below, next to compile_form_let(): compiles a binding form's body
 * and retires the scope, including any locals the body's internal defines
 * added. */
static void vm_compile_scope_body(FuncChunk* c, Node* node, int body_start,
                                  int saved_locals, int tail);

/** @return the slot the body prepass reserved for an internal definition of
 *          @p name in the scope being compiled, or -1 when it reserved none.
 *          A same-named binding from an enclosing scope, the builtin preamble
 *          or the Scheme prelude is a different location and is not one. */
static int vm_predeclared_definition_slot(FuncChunk* c, const char* name) {
    if (!c || !name) return -1;
    for (int i = c->n_locals - 1; i >= 0; i--) {
        if (!c->locals[i].predeclared_definition) continue;
        if (c->locals[i].depth != c->scope_depth) continue;
        if (strcmp(c->locals[i].name, name) == 0) return c->locals[i].slot;
    }
    return -1;
}

/* Internal definitions are mutually visible throughout an R7RS body.  Reserve
 * their locations before compiling any initializer so an earlier procedure
 * can capture a later sibling rather than being diagnosed as a global. */
static void vm_predeclare_scope_definitions(FuncChunk* c, Node* node,
                                            int body_start) {
    if (!c || !node) return;
    for (int i = body_start; i < node->n_children; ++i) {
        Node* form = node->children[i];
        if (!vm_is_definition_form(form) || form->n_children < 2 ||
            !eshkol_syntax_base_is(form->children[0]->symbol, "define")) continue;
        Node* name = form->children[1];
        const char* binding = name->type == N_SYMBOL ? name->symbol :
            (name->type == N_LIST && name->n_children > 0 &&
             name->children[0]->type == N_SYMBOL ? name->children[0]->symbol : NULL);
        /* Only a location THIS prepass already reserved counts as reserved:
         * a binding of the same name in an enclosing scope, in the preamble
         * or in the prelude is a different location, and an internal
         * definition establishes its own (R7RS 5.3.2). */
        if (!binding || vm_predeclared_definition_slot(c, binding) >= 0) continue;
        /* Internal definitions are locations, and function definitions must
         * capture the same cell for self/mutual recursion. */
        chunk_emit(c, OP_NIL, 0);
        chunk_emit(c, OP_VEC_CREATE, 1);
        int slot = add_local(c, binding);
        if (slot >= 0) {
            c->locals[slot].boxed = 1;
            c->locals[slot].predeclared_definition = 1;
        }
    }
}

/* The chunk chain from @p c (index 0) out to the root chunk, materialised
 * once per resolution so a reference costs one walk rather than one per
 * level examined. Lambda nesting has no fixed ceiling, so the chain is
 * sized to the nesting actually present; the small inline buffer covers
 * ordinary programs without allocating. */
#define VM_CHUNK_CHAIN_INLINE 64
typedef struct {
    FuncChunk** items;
    FuncChunk* inlined[VM_CHUNK_CHAIN_INLINE];
    int depth;
} VmChunkChain;

static int vm_chunk_chain_depth(const FuncChunk* c) {
    int depth = 0;
    for (const FuncChunk* p = c; p; p = p->enclosing) depth++;
    return depth;
}

/* Fills @p chain and returns its depth, or 0 when the chain could not be
 * materialised (the caller then resolves nothing and the name is reported
 * as it would be with no enclosing scope). */
static int vm_chunk_chain_open(VmChunkChain* chain, FuncChunk* c) {
    chain->depth = vm_chunk_chain_depth(c);
    chain->items = chain->inlined;
    if (chain->depth > VM_CHUNK_CHAIN_INLINE) {
        FuncChunk** grown = (FuncChunk**)malloc((size_t)chain->depth * sizeof(*grown));
        if (!grown) {
            vm_compile_error("unable to walk the enclosing scopes of a reference",
                             "the compiler could not record the scope chain");
            chain->depth = 0;
            return 0;
        }
        chain->items = grown;
    }
    int i = 0;
    for (FuncChunk* p = c; p; p = p->enclosing) chain->items[i++] = p;
    return chain->depth;
}

static void vm_chunk_chain_close(VmChunkChain* chain) {
    if (chain->items != chain->inlined) free(chain->items);
    chain->items = chain->inlined;
    chain->depth = 0;
}

/* Push the list of node->children[first..] with the elements evaluated left
 * to right, as every engine evaluates call operands. Each value is held in a
 * tracked operand local while later elements compile (so a binding form in
 * an element allocates above it), then the list is consed from the right and
 * the held values are dropped from under it. */
static void vm_compile_operand_list(FuncChunk* c, Node* node, int first) {
    int base = c->n_locals;
    /* One accumulator slot plus the element being consed: the operand stack
     * depth this form needs does not grow with the list's length, however
     * many elements are written. */
    chunk_emit(c, OP_NIL, 0);
    int acc = add_operand_local(c);
    if (acc < 0) {
        vm_compile_error("unable to allocate the operand-list accumulator", NULL);
        c->n_locals = base;
        return;
    }
    for (int i = first; i < node->n_children; i++) {
        /* The copy of the accumulator sits on the stack while the element
         * compiles, so it occupies a tracked slot: a binding form in the
         * element then allocates above it instead of over it. */
        int element_base = c->n_locals;
        chunk_emit(c, OP_GET_LOCAL, acc);
        add_operand_local(c);
        compile_expr(c, node->children[i], 0);
        c->n_locals = element_base;
        chunk_emit(c, OP_CONS, 0);          /* car = this element, cdr = acc */
        chunk_emit(c, OP_SET_LOCAL, acc);
    }
    chunk_emit(c, OP_GET_LOCAL, acc);
    chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_REVERSE_FRESH_LIST);
    chunk_emit(c, OP_POPN, 1);              /* retire the accumulator slot */
    c->n_locals = base;
}

/* One parameter-count bound for every engine: ESHKOL_MAX_PARAMETERS
 * (inc/eshkol/eshkol.h). A wider declaration is refused where it is written,
 * in the same terms the native code generator uses, instead of being
 * compiled with its arity silently dropped. The arity encoding
 * (inc/eshkol/backend/vm_func_arity.h) represents far more than this. */
static int vm_check_declared_arity(int fixed_params, const char* name) {
    if (fixed_params <= ESHKOL_MAX_PARAMETERS) return 1;
    /* One wording for every engine: the native code generator refuses the
     * same program in the same terms (checkProcedureParameterCount). */
    char message[192];
    snprintf(message, sizeof(message),
             "A procedure takes at most %d parameters; %s declares %llu",
             ESHKOL_MAX_PARAMETERS, name ? name : "this procedure",
             (unsigned long long)fixed_params);
    vm_compile_error(message, name);
    return 0;
}

static void vm_emit_call(FuncChunk* c, int argc, int tail) {
    if (!tail) {
        chunk_emit(c, OP_CALL, argc);
    } else if (c->tail_cleanup > 0) {
        chunk_emit(c, OP_TAIL_CALL_POPN,
                   VM_PACK_TAIL_CALL_POPN(c->tail_cleanup, argc));
    } else {
        chunk_emit(c, OP_TAIL_CALL, argc);
    }
}

/* ── R7RS §5.3.1 TOP-LEVEL REDEFINITION ─────────────────────────────────────
 *
 * "At the top level of a program, a definition
 *      (define <variable> <expression>)
 *  has essentially the same effect as the assignment expression
 *      (set! <variable> <expression>)
 *  if <variable> is bound to a non-syntax value."
 *
 * The VM binds each top-level define to a fresh stack slot, and resolve_local()
 * scans backwards, so a *later* reference already found the later definition.
 * What it could not do is update an *earlier* one: a procedure defined before
 * the redefinition captured the first definition's slot as an upvalue, so
 * calling it after the redefinition still ran the old body.
 *
 * Top-level captures are already by reference — compile_form_define() and
 * compile_form_lambda_2() convert every is_local upvalue of a top-level
 * closure into an open (stack-slot) upvalue via native call 151, precisely so
 * a later `set!` is visible. A redefinition is a `set!`, so assigning to the
 * existing slot instead of adding a second one gives R7RS semantics for free.
 *
 * This is restricted to names the *user program* defines more than once
 * (registered below from a pre-scan of the source). Applying it to any name
 * that merely already resolves would also capture the builtin preamble and
 * the Scheme prelude, whose slots are pre-registered before user code is
 * compiled: a user `(define (car x) ...)` would then rebind the slot the
 * prelude's own `map`/`fold` read through, letting user code break the
 * standard library. Native keeps the stdlib in a separately compiled object
 * where that cannot happen, so matching it here also preserves parity.
 */
/* Sized to the program: every name defined more than once is recorded. */
static const char** g_vm_redefined_names = NULL;
static int  g_vm_n_redefined = 0;
static int  g_vm_redefined_capacity = 0;

/** @brief Forget every registered redefined top-level name. */
static void vm_clear_redefined_toplevel_names(void) {
    g_vm_n_redefined = 0;
}

/* Top-level procedure bindings are allocated before any user form is
 * compiled. This lets mutually recursive definitions be separated by
 * expressions without changing those expressions' evaluation order. */
/* Loaded-module closures can contain more than 256 procedures (SBLC alone
 * crosses that threshold through core.blc/dbsp/ad helpers). Keep this table
 * live-sized instead of silently dropping reservations and later reporting
 * mangled private calls as undefined globals. The parse scratch limit remains
 * deliberately bounded; it is independent of the live reservation table. */
#define VM_MAX_FORWARD_FUNCTIONS 256
static const char** g_vm_forward_function_names = NULL;
static int *g_vm_forward_function_slots = NULL;
static int g_vm_forward_functions_capacity = 0;
static int g_vm_n_forward_functions = 0;

/** @brief Register @p name as defined more than once at the program's top
 *         level (idempotent). */
static void vm_add_redefined_toplevel_name(const char* name) {
    if (!name || !name[0]) return;
    for (int i = 0; i < g_vm_n_redefined; i++)
        if (strcmp(g_vm_redefined_names[i], name) == 0) return;
    if (g_vm_n_redefined >= g_vm_redefined_capacity) {
        int capacity = g_vm_redefined_capacity ? g_vm_redefined_capacity * 2 : 64;
        const char** grown = (const char**)vm_process_realloc(
            (void*)g_vm_redefined_names, (size_t)capacity * sizeof(*grown));
        if (!grown) {
            vm_compile_error("cannot grow the redefined top-level name table", name);
            return;
        }
        g_vm_redefined_names = grown;
        g_vm_redefined_capacity = capacity;
    }
    g_vm_redefined_names[g_vm_n_redefined] = vm_name_keep(name);
    g_vm_n_redefined++;
}

/** @return 1 if @p name is defined more than once at the top level of the
 *          program being compiled. */
static int vm_is_redefined_toplevel_name(const char* name) {
    if (!name || !name[0]) return 0;
    for (int i = 0; i < g_vm_n_redefined; i++)
        if (strcmp(g_vm_redefined_names[i], name) == 0) return 1;
    return 0;
}

/** @return the name a top-level `define` form binds — `x` for both
 *          `(define x v)` and `(define (x . args) body)` — or NULL if @p e is
 *          not a define form. */
static const char* vm_define_bound_name(Node* e) {
    if (!e || e->type != N_LIST || e->n_children < 2) return NULL;
    if (e->children[0]->type != N_SYMBOL) return NULL;
    if (!eshkol_syntax_base_is(e->children[0]->symbol, "define")) return NULL;
    Node* target = e->children[1];
    if (target->type == N_SYMBOL) return target->symbol;
    if (target->type == N_LIST && target->n_children >= 1 &&
        target->children[0]->type == N_SYMBOL) {
        return target->children[0]->symbol;
    }
    return NULL;
}

/** @return the procedure name bound by a function-definition form. */
static const char* vm_define_function_name(Node* e) {
    if (!e || e->type != N_LIST || e->n_children < 3 ||
        e->children[0]->type != N_SYMBOL ||
        !eshkol_syntax_base_is(e->children[0]->symbol, "define"))
        return NULL;
    Node* target = e->children[1];
    if (target->type == N_LIST && target->n_children >= 1 &&
        target->children[0]->type == N_SYMBOL)
        return target->children[0]->symbol;
    /* The long-form procedure definition has the same binding semantics as
     * shorthand: (define f (lambda (...) ...)).  Omitting it from the
     * predeclare pass leaves a mutually-recursive lambda unresolved when an
     * intervening top-level expression separates the definitions. */
    if (target->type == N_SYMBOL && e->children[2]->type == N_LIST &&
        e->children[2]->n_children >= 1 &&
        e->children[2]->children[0]->type == N_SYMBOL &&
        eshkol_syntax_base_is(e->children[2]->children[0]->symbol, "lambda"))
        return target->symbol;
    return NULL;
}

/** @brief Parse every top-level form of @p source into a growable array
 *         (src_ptr is saved and restored). The caller releases it with
 *         vm_free_source_forms(). A source unit has no fixed form ceiling. */
static Node** vm_parse_source_forms(const char* source, int* n_out) {
    *n_out = 0;
    if (!source) return NULL;
    const char* saved_src = src_ptr;
    src_ptr = source;
    int capacity = 256, n = 0;
    Node** forms = (Node**)malloc((size_t)capacity * sizeof(*forms));
    if (!forms) {
        vm_compile_error("cannot allocate the top-level form table", NULL);
        src_ptr = saved_src;
        return NULL;
    }
    while (1) {
        skip_ws();
        if (!*src_ptr) break;
        Node* expr = parse_sexp();
        if (!expr) break;
        if (n == capacity) {
            Node** grown = capacity <= INT_MAX / 2
                ? (Node**)realloc(forms, (size_t)capacity * 2 * sizeof(*forms)) : NULL;
            if (!grown) {
                free_node(expr);
                vm_compile_error("cannot grow the top-level form table", NULL);
                break;
            }
            forms = grown;
            capacity *= 2;
        }
        forms[n++] = expr;
    }
    src_ptr = saved_src;
    *n_out = n;
    return forms;
}

static void vm_free_source_forms(Node** forms, int n) {
    for (int i = 0; i < n; ++i) free_node(forms[i]);
    free(forms);
}

static void vm_clear_forward_function_slots(void) {
    g_vm_n_forward_functions = 0;
}

static int vm_grow_forward_function_slots(int needed) {
    if (needed <= g_vm_forward_functions_capacity) return 1;
    int capacity = g_vm_forward_functions_capacity ? g_vm_forward_functions_capacity : 256;
    while (capacity < needed) {
        if (capacity > 1000000) return 0;
        capacity *= 2;
    }
    void* names = vm_process_realloc((void*)g_vm_forward_function_names,
                          (size_t)capacity * sizeof(*g_vm_forward_function_names));
    if (!names) return 0;
    int* slots = vm_process_realloc(g_vm_forward_function_slots,
                         (size_t)capacity * sizeof(*g_vm_forward_function_slots));
    if (!slots) {
        /* Keep the successfully-grown names allocation; the old table remains
         * valid and the caller will fail closed rather than truncate. */
        g_vm_forward_function_names = names;
        return 0;
    }
    g_vm_forward_function_names = names;
    g_vm_forward_function_slots = slots;
    g_vm_forward_functions_capacity = capacity;
    return 1;
}

/** @return the predeclared root slot for @p name, or -1 if none exists. */
static int vm_forward_function_slot(FuncChunk* c, const char* name) {
    if (!c || c->enclosing != NULL || !name) return -1;
    for (int i = 0; i < g_vm_n_forward_functions; ++i)
        if (strcmp(g_vm_forward_function_names[i], name) == 0)
            return g_vm_forward_function_slots[i];
    return -1;
}

/** @brief Reserve one root slot for every unique, non-redefined function
 *         definition while preserving source order for execution. */
static void vm_reserve_function_slots(FuncChunk* c, Node** forms, int n) {
    if (!c || !forms) return;
    for (int i = 0; i < n; ++i) {
        const char* name = vm_define_function_name(forms[i]);
        if (!name || vm_is_redefined_toplevel_name(name)) continue;
        if (vm_forward_function_slot(c, name) >= 0) continue;
        if (!vm_grow_forward_function_slots(g_vm_n_forward_functions + 1)) {
            vm_compile_error("cannot grow forward-function binding table", name);
            return;
        }
        chunk_emit(c, OP_NIL, 0);
        int slot = add_local(c, name);
        g_vm_forward_function_names[g_vm_n_forward_functions] = vm_name_keep(name);
        g_vm_forward_function_slots[g_vm_n_forward_functions] = slot;
        g_vm_n_forward_functions++;
    }
}

static void vm_predeclare_function_slots(FuncChunk* c, Node** forms, int n) {
    vm_clear_forward_function_slots();
    vm_reserve_function_slots(c, forms, n);
}

/** @brief Parse a source string once to reserve its top-level procedure
 *         locations before the ESKB emitter's form-by-form pass. */
static void vm_prescan_forward_function_slots(FuncChunk* c, const char* source) {
    vm_clear_forward_function_slots();
    if (!c || !source) return;

    int n_forms = 0;
    Node** forms = vm_parse_source_forms(source, &n_forms);
    vm_predeclare_function_slots(c, forms, n_forms);
    vm_free_source_forms(forms, n_forms);
}

/** @brief Register every name that @p n top-level @p forms define more than
 *         once (R7RS §5.3.1). Replaces any previous registration. */
static void vm_register_redefined_from_forms(Node** forms, int n) {
    vm_clear_redefined_toplevel_names();
    if (!forms) return;

    /* Every defined name is compared, however many the unit has. */
    const char** seen = (const char**)malloc((size_t)(n > 0 ? n : 1) * sizeof(*seen));
    if (!seen) {
        vm_compile_error("cannot allocate the top-level definition table", NULL);
        return;
    }
    int n_seen = 0;
    for (int i = 0; i < n; i++) {
        const char* name = vm_define_bound_name(forms[i]);
        if (!name) continue;
        int already = 0;
        for (int s = 0; s < n_seen; s++)
            if (strcmp(seen[s], name) == 0) { already = 1; break; }
        if (already) vm_add_redefined_toplevel_name(name);
        else seen[n_seen++] = name;
    }
    free((void*)seen);
}

/** @brief Same as vm_register_redefined_from_forms() for a driver that has no
 *         parsed top-level array — parses @p source into a throw-away AST just
 *         to count the definitions. The parser has no registration side
 *         effects (macros are expanded during compilation, not parsing), so
 *         reading the source twice is safe. */
static void vm_prescan_redefined_toplevel_names(const char* source) {
    vm_clear_redefined_toplevel_names();
    if (!source) return;

    int n_forms = 0;
    Node** forms = vm_parse_source_forms(source, &n_forms);
    vm_register_redefined_from_forms(forms, n_forms);
    vm_free_source_forms(forms, n_forms);
}

/* First stack slot that belongs to the user program: every slot below it was
 * created by emit_builtin_preamble() or by the Scheme prelude. A redefinition
 * may only assign to a location the user program itself created — otherwise the
 * FIRST user definition of a name that happens to collide with a builtin (and
 * is then redefined) would overwrite the preamble's own closure slot, letting
 * user code rebind what the prelude's map/fold read through. Native keeps its
 * stdlib in a separately compiled object where that cannot happen; the
 * watermark keeps the VM matching it. */
static int g_vm_user_locals_base = 0;

/** @brief Mark @p n_locals as the boundary between prelude and user slots. */
static void vm_set_user_locals_base(int n_locals) {
    g_vm_user_locals_base = n_locals > 0 ? n_locals : 0;
}

/* The group-compilation driver in compile_and_run() pre-registers a NIL local
 * per member of a mutually-recursive define group before compiling any of
 * them, so inside a group `resolve_local` finds a slot that no definition has
 * run yet. Suppress the redefinition rule for that window. */
static int g_vm_predeclared_group_depth = 0;

/* Module files are compiled into the unit's root chunk, but unlike the main
 * source unit they arrive through vm_compile_module_by_name() after the main
 * two-pass prescan has already happened.  Keep a separate predeclaration
 * window for those files so a public definition may refer to a private helper
 * written later in the module.  The definitions still use the ordinary root
 * slots and closure/upvalue machinery; this flag only makes the existing slot
 * visible while the module's forms are compiled. */
static int g_vm_module_predeclared_depth = 0;

static int vm_local_slot_is_boxed(const FuncChunk* c, int slot) {
    if (!c || slot < 0) return 0;
    for (int li = c->n_locals - 1; li >= 0; --li)
        if (c->locals[li].slot == slot && c->locals[li].boxed) return 1;
    return 0;
}

static int vm_redefinition_target_slot(FuncChunk* c, const char* name);

static void vm_mark_local_slot_boxed(FuncChunk* c, int slot) {
    if (!c || slot < 0) return;
    for (int li = c->n_locals - 1; li >= 0; --li) {
        if (c->locals[li].slot == slot) {
            c->locals[li].boxed = 1;
            return;
        }
    }
}

/* Compile a simple top-level definition that the whole-unit boxing scan has
 * identified as captured and mutated. Existing cells must be updated in
 * place; allocating a fresh box makes already-created closures observe the
 * stale cell. */
static void vm_compile_boxed_variable_define(FuncChunk* c, Node* node) {
    const char* name = node->children[1]->symbol;
    int slot = vm_redefinition_target_slot(c, name);
    if (slot >= 0 && vm_local_slot_is_boxed(c, slot)) {
        compile_expr(c, node, 0);
        return;
    }
    compile_expr(c, node->children[2], 0);
    chunk_emit(c, OP_VEC_CREATE, 1);
    if (slot >= 0) {
        chunk_emit(c, OP_SET_LOCAL, slot);
        vm_mark_local_slot_boxed(c, slot);
    } else {
        slot = add_local(c, name);
        vm_mark_local_slot_boxed(c, slot);
    }
}

/** @return the existing top-level user slot a definition of @p name must
 *          assign to, or -1 when this define should create a new binding.
 *
 * R7RS top-level define is assignment to an existing location, including a
 * location introduced by a loaded module or by the complete-unit forward
 * predeclare pass. The old implementation consulted only the duplicate-name
 * prescan and therefore missed cross-file redefinitions; it also rejected
 * boxed locations even though the location is the box's element. */
static int vm_redefinition_target_slot(FuncChunk* c, const char* name) {
    if (!c || c->enclosing != NULL) return -1;          /* top level only */
    if (g_vm_predeclared_group_depth > 0) return -1;

    int slot = resolve_local(c, name);
    if (slot < 0) return -1;
    if (slot < g_vm_user_locals_base) return -1;   /* prelude/builtin location */
    return slot;
}

/** @return 1 when @p name is bound by USER code somewhere in scope — a
 *          parameter or let/lambda local of any chunk on the scope chain, or
 *          a root-chunk slot at or above the user-locals watermark.
 *
 * SW-24 (ESH-0070 class): the builtin-procedure fast paths in compile_expr
 * (arithmetic/comparison opcodes, car/cdr chains, display, …) dispatch on
 * the head SYMBOL alone, so `(define + (lambda (a b) (* a b))) (+ 3 4)`
 * still emitted OP_ADD and printed 7. A user binding must shadow the fast
 * path; the preamble/prelude's own bindings (root slots BELOW the
 * watermark) must not, because the fast paths intentionally implement
 * exactly those. A watermark of 0 means user code has not started yet (the
 * prelude itself is being compiled), so nothing counts as a user rebinding.
 */
static int vm_head_user_rebound(FuncChunk* c, const Node* identifier) {
    for (FuncChunk* p = c; p; p = p->enclosing) {
        int slot = resolve_macro_local(p, identifier);
        if (slot >= 0) {
            if (p->enclosing == NULL)
                return g_vm_user_locals_base > 0 && slot >= g_vm_user_locals_base;
            return 1;
        }
    }
    return 0;
}

/* The core module's binary compose is the two-procedure case of this
 * variadic fallback. An ordinary lexical or module binding takes precedence. */
static void compile_compose_procedure(FuncChunk* c) {
    int outer_jump = placeholder(c);
    int outer = chunk_add_const(c, INT_VAL(VM_PACK_FUNC_ARITY(c->code_len, VM_FUNC_ARITY_VARIADIC)));
    chunk_emit(c, OP_PACK_REST, 0);
    chunk_emit(c, OP_GET_LOCAL, 0);
    chunk_emit(c, OP_NATIVE_CALL, 136); /* reverse the procedures once */

    int inner_jump = placeholder(c);
    int inner = chunk_add_const(c, INT_VAL(VM_PACK_FUNC_ARITY(c->code_len, 1)));
    chunk_emit(c, OP_GET_UPVALUE, 0);   /* local 1: remaining procedures */
    int loop = c->code_len;
    chunk_emit(c, OP_GET_LOCAL, 1);
    chunk_emit(c, OP_NULL_P, 0);
    int apply = placeholder(c);
    chunk_emit(c, OP_GET_LOCAL, 0);     /* local 0: result so far */
    chunk_emit(c, OP_RETURN, 0);

    patch(c, apply, OP_JUMP_IF_FALSE, c->code_len);
    chunk_emit(c, OP_GET_LOCAL, 1);
    chunk_emit(c, OP_CAR, 0);
    chunk_emit(c, OP_GET_LOCAL, 0);
    chunk_emit(c, OP_CALL, 1);
    chunk_emit(c, OP_SET_LOCAL, 0);
    chunk_emit(c, OP_GET_LOCAL, 1);
    chunk_emit(c, OP_CDR, 0);
    chunk_emit(c, OP_SET_LOCAL, 1);
    chunk_emit(c, OP_LOOP, loop);

    patch(c, inner_jump, OP_JUMP, c->code_len);
    chunk_emit_closure(c, inner, 1);
    chunk_emit(c, OP_RETURN, 0);
    patch(c, outer_jump, OP_JUMP, c->code_len);
    chunk_emit_closure(c, outer, 0);
}

static void compile_operands_tracked(FuncChunk* c, Node* node, int first, int last) {
    for (int i = first; i <= last; i++) {
        compile_expr(c, node->children[i], 0);
        add_operand_local(c);
    }
}

/** @brief Emit bytecode that constructs a quoted-symbol value: packs
 *         @p symbol's bytes into 8-byte constant chunks and passes them to
 *         native call 101 (symbol construction). Shared by compile_quote()
 *         and compile_quasiquote() paths that need to quote a bare
 *         symbol. */
static void compile_symbol_literal(FuncChunk* c, const char* symbol) {
    /* A symbol in data never carries a syntax color (ADR-0026). */
    compile_packed_text(c, symbol ? symbol : "",
                        symbol ? eshkol_syntax_base_length(symbol) : 0, 1);
}

static int vm_qq_form(Node* node, const char* name) {
    return node && node->type == N_LIST && !node->is_vector &&
           node->n_children == 2 && is_sym(node->children[0], name);
}

static int vm_is_dot(Node* node) {
    return !node->is_verbatim && is_sym(node, ".");
}

/* Evaluate escapes in template order, then construct the list from its cdr
 * toward its car. Tracked operands keep binding forms in escapes independent
 * of the values already on the stack. */
static void compile_quasiquote(FuncChunk* c, Node* node, int depth) {
    if (node->type != N_LIST ||
        (!node->is_vector && node->n_children == 3 &&
         is_sym(node->children[0], "exact-rational") &&
         node->children[1]->type == N_NUMBER &&
         node->children[2]->type == N_NUMBER)) {
        compile_quote(c, node);
        return;
    }

    int splice = vm_qq_form(node, "unquote-splicing");
    int unquote = vm_qq_form(node, "unquote");
    if (depth == 1 && (unquote || splice)) {
        compile_expr(c, node->children[1], 0);
        return;
    }
    if (unquote || splice) depth--;
    else if (vm_qq_form(node, "quasiquote")) depth++;

    int start = node->is_vector ? 1 : 0;
    int end = node->n_children;
    Node* tail = NULL;
    if (!node->is_vector && end >= 3 && vm_is_dot(node->children[end - 2])) {
        tail = node->children[end - 1];
        end -= 2;
    }

    int saved_locals = c->n_locals;
    for (int i = start; i < end; i++) {
        compile_quasiquote(c, node->children[i], depth);
        add_operand_local(c);
    }
    if (tail) compile_quasiquote(c, tail, depth);
    else chunk_emit(c, OP_NIL, 0);
    int tail_slot = add_operand_local(c);

    for (int i = end - 1; i >= start; i--) {
        int slot = saved_locals + i - start;
        if (depth == 1 && vm_qq_form(node->children[i], "unquote-splicing")) {
            chunk_emit(c, OP_GET_LOCAL, slot);
            chunk_emit(c, OP_GET_LOCAL, tail_slot);
            chunk_emit(c, OP_NATIVE_CALL, 135); /* append */
        } else {
            chunk_emit(c, OP_GET_LOCAL, tail_slot);
            chunk_emit(c, OP_GET_LOCAL, slot);
            chunk_emit(c, OP_CONS, 0);
        }
        chunk_emit(c, OP_SET_LOCAL, tail_slot);
    }
    if (node->is_vector) chunk_emit(c, OP_NATIVE_CALL, 227); /* list->vector */
    if (end > start) chunk_emit(c, OP_POPN, end - start);
    c->n_locals = saved_locals;
}

/* compile_depth tracked in global context — not in CompilerContext struct
 * because it's transient per-compilation, not persistent state */
static int compile_depth = 0;

/** @brief Recursion-depth-guarded wrapper around compile_expr_impl():
 *         bumps/checks compile_depth (erroring past 1000 nested
 *         expressions) around the actual compilation call. */
static void vm_compile_error(const char* message, const char* detail);

/* A let-family binding may carry a type annotation, `(name : type init)`, as
 * the native reader accepts. Types (refinements included, ADR-0044) are checked
 * by the front-end bridge before this compiler runs, so here the annotation is
 * dropped once, in place, and every let form below sees `(name init)`. */
static void vm_strip_binding_annotations(Node* node) {
    if (!node || node->type != N_LIST || node->n_children < 3) return;
    Node* head = node->children[0];
    if (!head || head->type != N_SYMBOL) return;
    if (!eshkol_syntax_base_is(head->symbol, "let") && !eshkol_syntax_base_is(head->symbol, "let*") &&
        !eshkol_syntax_base_is(head->symbol, "letrec") && !eshkol_syntax_base_is(head->symbol, "letrec*"))
        return;
    Node* bindings = node->children[1];
    if (bindings && bindings->type == N_SYMBOL && node->n_children >= 4) bindings = node->children[2];
    if (!bindings || bindings->type != N_LIST || bindings->is_vector) return;
    for (int i = 0; i < bindings->n_children; ++i) {
        Node* b = bindings->children[i];
        if (!b || b->type != N_LIST || b->n_children != 4) continue;
        Node* colon = b->children[1];
        if (!colon || colon->type != N_SYMBOL || !eshkol_syntax_base_is(colon->symbol, ":")) continue;
        b->children[1] = b->children[3];
        b->n_children = 2;
    }
}

/* ── HoTT forms (ADR-0043) ─────────────────────────────────────────────── */

static EshkolHottFormFn g_vm_hott_form = NULL;

void eshkol_vm_install_hott_form(EshkolHottFormFn fn) { g_vm_hott_form = fn; }

/* A new compilation unit: a fresh kernel, so declarations never carry over between programs. */
static void vm_hott_begin_unit(void) {
    if (!g_vm_hott_form) return;
    int ok = 1;
    char* r = g_vm_hott_form(NULL, &ok);
    free(r);
}

/* Print a HoTT form back to text (kernel syntax: symbols, naturals, lists).
 * Returns 0 on success, -1 for a datum outside the kernel syntax. */
typedef struct { char* p; size_t len, cap; } VmHottText;

static int vm_hott_append(VmHottText* t, const char* s) {
    size_t n = strlen(s);
    if (t->len + n + 1 > t->cap) {
        size_t cap = t->cap ? t->cap * 2 : 256;
        while (cap < t->len + n + 1) cap *= 2;
        char* p = (char*)realloc(t->p, cap);
        if (!p) return -1;
        t->p = p;
        t->cap = cap;
    }
    memcpy(t->p + t->len, s, n + 1);
    t->len += n;
    return 0;
}

static int vm_hott_print(const Node* n, VmHottText* t) {
    if (n->type == N_SYMBOL) return vm_hott_append(t, n->symbol);
    if (n->type == N_NUMBER && n->is_int && n->ival >= 0) {
        char tmp[32];
        snprintf(tmp, sizeof tmp, "%lld", (long long)n->ival);
        return vm_hott_append(t, tmp);
    }
    if (n->type == N_LIST && !n->is_vector && !n->is_quote_sugar) {
        if (vm_hott_append(t, "(") < 0) return -1;
        for (int i = 0; i < n->n_children; i++) {
            if (i && vm_hott_append(t, " ") < 0) return -1;
            if (vm_hott_print(n->children[i], t) < 0) return -1;
        }
        return vm_hott_append(t, ")");
    }
    return -1;
}

/* (hott decl...): checked, no code. (hott-eval term): the normal form, as a quoted datum. */
static void compile_hott_form(FuncChunk* c, Node* node) {
    int is_eval = is_sym(node->children[0], "hott-eval");
    if (!g_vm_hott_form) {
        vm_compile_error("this build cannot check HoTT forms",
                         "no HoTT kernel is installed; link a driver that calls "
                         "eshkol_vm_install_hott_form()");
        return;
    }
    VmHottText text = {NULL, 0, 0};
    if (vm_hott_print(node, &text) < 0) {
        free(text.p);
        vm_compile_error("HoTT form contains a datum outside the kernel syntax", NULL);
        return;
    }
    int ok = 1;
    char* result = g_vm_hott_form(text.p, &ok);
    free(text.p);
    if (!ok || !result) {
        vm_compile_error("HoTT: form rejected by the cubical kernel", result);
        free(result);
        return;
    }
    if (is_eval) {
        Node* datum = parse_sexp_from_string(result);
        if (!datum) {
            vm_compile_error("HoTT: the normal form could not be read back", result);
        } else {
            compile_quote(c, datum);
        }
    } else {
        chunk_emit(c, OP_VOID, 0);  /* a declaration is an expression with no value */
    }
    free(result);
}

/* ── Hardware Layout, Static-Assert & Unsafe-Asm Compiler Support (PR #960 parity) ── */

#define VM_MAX_HARDWARE_LAYOUTS 256
#define VM_MAX_LAYOUT_FIELDS    256

typedef struct VmLayoutField {
    const char*    name;           /* interned (vm_name_keep), any length */
    const char*    type_name;
    VmLowLevelType scalar_type;
    uint64_t       byte_offset;
    uint64_t       elem_size;
    uint64_t       total_size;
    uint64_t       alignment;
    uint64_t       array_count;
    uint32_t       bit_offset;
    uint32_t       bit_width;
    int            is_array;
    int            is_nested_layout;
    int            is_bitfield;
} VmLayoutField;

typedef struct VmLayoutDef {
    const char*    name;           /* interned (vm_name_keep), any length */
    uint64_t       size;
    uint64_t       alignment;
    uint64_t       explicit_align;
    int            is_packed;
    int            side_effect_free_read;
    int            n_fields;
    VmLayoutField* fields;
} VmLayoutDef;

static VmLayoutDef g_vm_layouts[VM_MAX_HARDWARE_LAYOUTS];
static int g_vm_n_layouts = 0;

static int vm_layout_align_up(uint64_t v, uint64_t a, uint64_t* out) {
    if (a <= 1) {
        *out = v;
        return 1;
    }
    uint64_t mask = a - 1;
    if (v > UINT64_MAX - mask) {
        return 0;
    }
    *out = (v + mask) & ~mask;
    return 1;
}

static VmLayoutDef* vm_find_layout(const char* name) {
    if (!name) return NULL;
    for (int i = 0; i < g_vm_n_layouts; i++) {
        if (strcmp(g_vm_layouts[i].name, name) == 0) {
            return &g_vm_layouts[i];
        }
    }
    return NULL;
}

static const VmLayoutField* vm_find_layout_field(const VmLayoutDef* layout, const char* fname) {
    if (!layout || !fname) return NULL;
    for (int i = 0; i < layout->n_fields; i++) {
        if (strcmp(layout->fields[i].name, fname) == 0) {
            return &layout->fields[i];
        }
    }
    return NULL;
}

static int vm_eval_const_layout_expr(const Node* expr, int64_t* out_val, const char* who);

static int vm_resolve_layout_type_metrics(const Node* type_node,
                                          uint64_t* out_size,
                                          uint64_t* out_align,
                                          const char* who) {
    if (!type_node || !out_size || !out_align) return 0;

    /* Fixed inline array: (array <elem-type> <count>) */
    if (type_node->type == N_LIST && type_node->n_children >= 1 &&
        is_sym(type_node->children[0], "array")) {
        if (type_node->n_children != 3) {
            vm_compile_error("(array <elem-type> <count>) requires 2 arguments", who);
            return 0;
        }
        int64_t count = 0;
        if (!vm_eval_const_layout_expr(type_node->children[2], &count, who) || count <= 0) {
            vm_compile_error("array count must be a positive compile-time integer", who);
            return 0;
        }
        uint64_t elem_size = 0, elem_align = 1;
        if (!vm_resolve_layout_type_metrics(type_node->children[1], &elem_size, &elem_align, who)) {
            return 0;
        }
        if (elem_size != 0 && (uint64_t)count > UINT64_MAX / elem_size) {
            vm_compile_error("array size overflow in layout type", who);
            return 0;
        }
        *out_size = elem_size * (uint64_t)count;
        *out_align = elem_align;
        return 1;
    }

    if (type_node->type != N_SYMBOL || !type_node->symbol[0]) {
        vm_compile_error("expected a machine scalar type, layout name, or (array T N)", who);
        return 0;
    }

    const VmLayoutDef* def = vm_find_layout(type_node->symbol);
    if (def) {
        *out_size = def->size;
        *out_align = def->alignment;
        return 1;
    }

    VmLowLevelType st = VM_LLTYPE_INVALID;
    if (vm_llmem_parse_type(type_node->symbol, false, &st) != VM_LLMEM_OK ||
        !vm_llmem_type_is_layout_scalar(st)) {
        vm_compile_error("unknown layout or scalar type", type_node->symbol);
        return 0;
    }
    uint64_t sz = (uint64_t)vm_llmem_type_size(st);
    *out_size = sz;
    *out_align = sz;
    return 1;
}

static int vm_eval_const_layout_expr(const Node* expr, int64_t* out_val, const char* who) {
    if (!expr || !out_val) return 0;
    if (expr->type == N_NUMBER) {
        *out_val = expr->is_int ? expr->ival : (int64_t)expr->numval;
        return 1;
    }
    if (expr->type == N_BOOL) {
        *out_val = expr->numval != 0 ? 1 : 0;
        return 1;
    }
    if (expr->type != N_LIST || expr->n_children < 1 ||
        expr->children[0]->type != N_SYMBOL || !expr->children[0]->symbol[0]) {
        vm_compile_error("non-constant expression in compile-time layout evaluation", who);
        return 0;
    }

    const char* fn = expr->children[0]->symbol;
    if (strcmp(fn, "sizeof") == 0 || strcmp(fn, "alignof") == 0) {
        if (expr->n_children != 2) {
            vm_compile_error("sizeof/alignof requires exactly 1 type/layout argument", who);
            return 0;
        }
        uint64_t sz = 0, al = 1;
        if (!vm_resolve_layout_type_metrics(expr->children[1], &sz, &al, fn)) {
            return 0;
        }
        *out_val = (int64_t)(strcmp(fn, "sizeof") == 0 ? sz : al);
        return 1;
    }
    if (strcmp(fn, "offsetof") == 0 || strcmp(fn, "bit-offset") == 0) {
        if (expr->n_children != 3 ||
            expr->children[1]->type != N_SYMBOL ||
            expr->children[2]->type != N_SYMBOL) {
            vm_compile_error("offsetof/bit-offset requires (<layout> <field>)", who);
            return 0;
        }
        const VmLayoutDef* def = vm_find_layout(expr->children[1]->symbol);
        if (!def) {
            vm_compile_error("unknown layout", expr->children[1]->symbol);
            return 0;
        }
        const VmLayoutField* f = vm_find_layout_field(def, expr->children[2]->symbol);
        if (!f) {
            vm_compile_error("unknown layout field", expr->children[2]->symbol);
            return 0;
        }
        *out_val = (int64_t)(strcmp(fn, "offsetof") == 0 ? f->byte_offset : f->bit_offset);
        return 1;
    }
    if (strcmp(fn, "and") == 0) {
        for (int i = 1; i < expr->n_children; i++) {
            int64_t v = 0;
            if (!vm_eval_const_layout_expr(expr->children[i], &v, who)) return 0;
            if (v == 0) { *out_val = 0; return 1; }
        }
        *out_val = 1;
        return 1;
    }
    if (strcmp(fn, "or") == 0) {
        for (int i = 1; i < expr->n_children; i++) {
            int64_t v = 0;
            if (!vm_eval_const_layout_expr(expr->children[i], &v, who)) return 0;
            if (v != 0) { *out_val = 1; return 1; }
        }
        *out_val = 0;
        return 1;
    }
    if (strcmp(fn, "not") == 0 && expr->n_children == 2) {
        int64_t a = 0;
        if (!vm_eval_const_layout_expr(expr->children[1], &a, who)) return 0;
        *out_val = (a == 0) ? 1 : 0;
        return 1;
    }
    if (expr->n_children == 3) {
        int64_t a = 0, b = 0;
        if (!vm_eval_const_layout_expr(expr->children[1], &a, who)) return 0;
        if (!vm_eval_const_layout_expr(expr->children[2], &b, who)) return 0;
        if (strcmp(fn, "+") == 0) { *out_val = a + b; return 1; }
        if (strcmp(fn, "-") == 0) { *out_val = a - b; return 1; }
        if (strcmp(fn, "*") == 0) { *out_val = a * b; return 1; }
        if (strcmp(fn, "quotient") == 0 && b != 0 && !(a == INT64_MIN && b == -1)) { *out_val = a / b; return 1; }
        if (strcmp(fn, "remainder") == 0 && b != 0 && !(a == INT64_MIN && b == -1)) { *out_val = a % b; return 1; }
        if (strcmp(fn, "=") == 0) { *out_val = (a == b) ? 1 : 0; return 1; }
        if (strcmp(fn, "<") == 0) { *out_val = (a < b) ? 1 : 0; return 1; }
        if (strcmp(fn, "<=") == 0) { *out_val = (a <= b) ? 1 : 0; return 1; }
        if (strcmp(fn, ">") == 0) { *out_val = (a > b) ? 1 : 0; return 1; }
        if (strcmp(fn, ">=") == 0) { *out_val = (a >= b) ? 1 : 0; return 1; }
    }

    vm_compile_error("unsupported compile-time layout operator", fn);
    return 0;
}

static int vm_register_hardware_layout(Node* node, int allow_redefine) {
    if (!node || node->n_children < 3) {
        vm_compile_error("define-layout requires a layout name and at least one field", NULL);
        return 0;
    }
    if (node->children[1]->type != N_SYMBOL || !node->children[1]->symbol[0]) {
        vm_compile_error("define-layout expects a symbol name as its first argument", NULL);
        return 0;
    }
    const char* layout_name = node->children[1]->symbol;
    VmLayoutDef* existing = vm_find_layout(layout_name);
    if (existing && !allow_redefine) {
        return 1;
    }

    VmLayoutDef def;
    memset(&def, 0, sizeof(def));
    def.name = vm_name_keep(layout_name);

    int idx = 2;
    while (idx < node->n_children &&
           node->children[idx]->type == N_SYMBOL &&
           node->children[idx]->symbol[0] == ':') {
        const char* mod = node->children[idx]->symbol;
        if (strcmp(mod, ":repr-c") == 0) {
            idx++;
        } else if (strcmp(mod, ":packed") == 0) {
            def.is_packed = 1;
            idx++;
        } else if (strcmp(mod, ":side-effect-free-read") == 0) {
            def.side_effect_free_read = 1;
            idx++;
        } else if (strcmp(mod, ":align") == 0) {
            if (idx + 1 >= node->n_children) {
                vm_compile_error("define-layout: :align requires a power-of-two integer", layout_name);
                return 0;
            }
            int64_t aval = 0;
            if (!vm_eval_const_layout_expr(node->children[idx + 1], &aval, "define-layout") ||
                aval <= 0 || ((aval & (aval - 1)) != 0)) {
                vm_compile_error("define-layout: :align must be a positive power-of-two integer", layout_name);
                return 0;
            }
            def.explicit_align = (uint64_t)aval;
            idx += 2;
        } else {
            vm_compile_error("define-layout: unsupported layout modifier", mod);
            return 0;
        }
    }

    int num_fields = node->n_children - idx;
    if (num_fields <= 0 || num_fields > VM_MAX_LAYOUT_FIELDS) {
        vm_compile_error("define-layout requires between 1 and 256 fields", layout_name);
        return 0;
    }

    /* Registered layouts outlive any one embedded instance (see "Identifier
     * storage"), so their field tables use the process allocator. */
    VmLayoutField* fields = (VmLayoutField*)vm_process_realloc(
        NULL, (size_t)num_fields * sizeof(VmLayoutField));
    if (fields) memset(fields, 0, (size_t)num_fields * sizeof(VmLayoutField));
    if (!fields) {
        vm_compile_error("define-layout: out of memory allocating field table", layout_name);
        return 0;
    }

    uint64_t cur_offset = 0;
    uint64_t max_align = 1;
    int in_bf = 0;
    uint64_t bf_unit_offset = 0;
    uint64_t bf_unit_size = 0;
    uint32_t bf_unit_bits = 0;
    uint32_t bf_next_bit = 0;
    int n_out = 0;

    for (; idx < node->n_children; idx++) {
        Node* fn_node = node->children[idx];
        if (!fn_node || fn_node->type != N_LIST || fn_node->n_children < 2 ||
            fn_node->children[0]->type != N_SYMBOL || !fn_node->children[0]->symbol[0]) {
            vm_process_free(fields);
            vm_compile_error("define-layout: each field must be (<name> <type> [:bits N])", layout_name);
            return 0;
        }

        const char* fname = fn_node->children[0]->symbol;
        for (int k = 0; k < n_out; k++) {
            if (strcmp(fields[k].name, fname) == 0) {
                vm_process_free(fields);
                vm_compile_error("define-layout: duplicate field", fname);
                return 0;
            }
        }

        VmLayoutField* f = &fields[n_out];
        memset(f, 0, sizeof(*f));
        f->name = vm_name_keep(fname);
        f->array_count = 1;

        Node* ftype_node = fn_node->children[1];

        if (fn_node->n_children == 4) {
            if (!is_sym(fn_node->children[2], ":bits")) {
                vm_process_free(fields);
                vm_compile_error("define-layout: expected ':bits <width>'", fname);
                return 0;
            }
            int64_t bw = 0;
            if (!vm_eval_const_layout_expr(fn_node->children[3], &bw, "define-layout") || bw <= 0) {
                vm_process_free(fields);
                vm_compile_error("define-layout: :bits width must be a positive integer", fname);
                return 0;
            }
            f->is_bitfield = 1;
            f->bit_width = (uint32_t)bw;
        } else if (fn_node->n_children != 2) {
            vm_process_free(fields);
            vm_compile_error("define-layout: invalid field descriptor", fname);
            return 0;
        }

        if (f->is_bitfield) {
            if (ftype_node->type != N_SYMBOL || !ftype_node->symbol[0]) {
                vm_process_free(fields);
                vm_compile_error("define-layout: bitfield requires an unsigned scalar integer type", fname);
                return 0;
            }
            VmLowLevelType st = VM_LLTYPE_INVALID;
            if (vm_llmem_parse_type(ftype_node->symbol, false, &st) != VM_LLMEM_OK ||
                !vm_llmem_type_is_integer(st) || vm_llmem_type_is_signed(st)) {
                vm_process_free(fields);
                vm_compile_error("define-layout: bitfield requires an unsigned integer base type", fname);
                return 0;
            }
            uint64_t unit_size = (uint64_t)vm_llmem_type_size(st);
            uint64_t unit_align = unit_size;
            uint32_t unit_bits = (uint32_t)(unit_size * 8);
            if (f->bit_width > unit_bits) {
                vm_process_free(fields);
                vm_compile_error("define-layout: bitfield width exceeds storage unit", fname);
                return 0;
            }

            f->type_name = vm_name_keep(ftype_node->symbol);
            f->scalar_type = st;
            f->elem_size = unit_size;
            f->total_size = unit_size;
            f->alignment = def.is_packed ? 1 : unit_align;

            if (in_bf && bf_unit_size == unit_size && (bf_next_bit + f->bit_width <= bf_unit_bits)) {
                f->byte_offset = bf_unit_offset;
                f->bit_offset = bf_next_bit;
                bf_next_bit += f->bit_width;
            } else {
                uint64_t eff_align = def.is_packed ? 1 : unit_align;
                if (!vm_layout_align_up(cur_offset, eff_align, &bf_unit_offset) ||
                    unit_size > UINT64_MAX - bf_unit_offset) {
                    vm_process_free(fields);
                    vm_compile_error("define-layout: layout size overflow", layout_name);
                    return 0;
                }
                cur_offset = bf_unit_offset + unit_size;
                if (eff_align > max_align) max_align = eff_align;
                bf_unit_size = unit_size;
                bf_unit_bits = unit_bits;
                bf_next_bit = f->bit_width;
                in_bf = 1;
                f->byte_offset = bf_unit_offset;
                f->bit_offset = 0;
            }
        } else {
            in_bf = 0;
            Node* elem_node = ftype_node;
            if (ftype_node->type == N_LIST && ftype_node->n_children >= 1 &&
                is_sym(ftype_node->children[0], "array")) {
                if (ftype_node->n_children != 3) {
                    vm_process_free(fields);
                    vm_compile_error("define-layout: (array T N) requires 2 arguments", fname);
                    return 0;
                }
                int64_t cnt = 0;
                if (!vm_eval_const_layout_expr(ftype_node->children[2], &cnt, "define-layout") || cnt <= 0) {
                    vm_process_free(fields);
                    vm_compile_error("define-layout: array length must be a positive integer", fname);
                    return 0;
                }
                f->is_array = 1;
                f->array_count = (uint64_t)cnt;
                elem_node = ftype_node->children[1];
            }

            if (!elem_node || elem_node->type != N_SYMBOL || !elem_node->symbol[0]) {
                vm_process_free(fields);
                vm_compile_error("define-layout: invalid field element type", fname);
                return 0;
            }
            f->type_name = vm_name_keep(elem_node->symbol);

            uint64_t elem_size = 0, elem_align = 1;
            const VmLayoutDef* nested = vm_find_layout(elem_node->symbol);
            if (nested) {
                f->is_nested_layout = 1;
                elem_size = nested->size;
                elem_align = nested->alignment;
            } else {
                VmLowLevelType st = VM_LLTYPE_INVALID;
                if (vm_llmem_parse_type(elem_node->symbol, false, &st) != VM_LLMEM_OK ||
                    !vm_llmem_type_is_layout_scalar(st)) {
                    vm_process_free(fields);
                    vm_compile_error("define-layout: unknown field type", elem_node->symbol);
                    return 0;
                }
                f->scalar_type = st;
                elem_size = (uint64_t)vm_llmem_type_size(st);
                elem_align = elem_size;
            }

            uint64_t eff_align = def.is_packed ? 1 : elem_align;
            if (!vm_layout_align_up(cur_offset, eff_align, &cur_offset)) {
                vm_process_free(fields);
                vm_compile_error("define-layout: layout alignment offset overflow", layout_name);
                return 0;
            }
            if (elem_size != 0 && f->array_count > UINT64_MAX / elem_size) {
                vm_process_free(fields);
                vm_compile_error("define-layout: array field size overflow", fname);
                return 0;
            }
            uint64_t total_size = elem_size * f->array_count;
            if (total_size > UINT64_MAX - cur_offset) {
                vm_process_free(fields);
                vm_compile_error("define-layout: layout size overflow", layout_name);
                return 0;
            }
            f->byte_offset = cur_offset;
            f->elem_size = elem_size;
            f->total_size = total_size;
            f->alignment = eff_align;
            cur_offset += total_size;
            if (eff_align > max_align) max_align = eff_align;
        }

        n_out++;
    }

    def.alignment = def.is_packed ? 1 : max_align;
    if (def.explicit_align > def.alignment) {
        def.alignment = def.explicit_align;
    }
    if (!vm_layout_align_up(cur_offset, def.alignment, &def.size)) {
        vm_process_free(fields);
        vm_compile_error("define-layout: final layout size overflow", layout_name);
        return 0;
    }
    def.n_fields = n_out;
    def.fields = fields;

    if (existing) {
        vm_process_free(existing->fields);
        *existing = def;
    } else {
        if (g_vm_n_layouts >= VM_MAX_HARDWARE_LAYOUTS) {
            vm_process_free(fields);
            vm_compile_error("define-layout: hardware layout table full", layout_name);
            return 0;
        }
        g_vm_layouts[g_vm_n_layouts++] = def;
    }
    return 1;
}

static uint64_t vm_pack_layout_field_desc(const VmLayoutField* field, int is_volatile) {
    return ((uint64_t)(field->scalar_type & 0xFFu)) |
           (((uint64_t)(field->bit_offset & 0xFFu)) << 8) |
           (((uint64_t)(field->bit_width & 0xFFu)) << 16) |
           (((uint64_t)(field->is_bitfield ? 1u : 0u)) << 24) |
           (((uint64_t)(is_volatile ? 1u : 0u)) << 25);
}

static void vm_compile_layout_field_access(FuncChunk* c, Node* node,
                                           int is_set, int is_volatile, int is_addr,
                                           const char* who) {
    if (!node || node->n_children < 4) {
        vm_compile_error("layout field access requires (<layout> <ptr> <field> ...)", who);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if (node->children[1]->type != N_SYMBOL || node->children[3]->type != N_SYMBOL) {
        vm_compile_error("layout field access requires symbol names for layout and field", who);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    const VmLayoutDef* layout = vm_find_layout(node->children[1]->symbol);
    if (!layout) {
        vm_compile_error("unknown layout", node->children[1]->symbol);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    const VmLayoutField* field = vm_find_layout_field(layout, node->children[3]->symbol);
    if (!field) {
        vm_compile_error("unknown layout field", node->children[3]->symbol);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    int expected_children = is_set
        ? (field->is_array ? 6 : 5)
        : (field->is_array ? 5 : 4);
    int allow_array_base_addr = is_addr && field->is_array && node->n_children == 4;
    if (node->n_children != expected_children && !allow_array_base_addr) {
        vm_compile_error("wrong argument count for layout field access", field->name);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    if (!is_addr && field->is_nested_layout) {
        vm_compile_error("nested layout field must be addressed with field-addr", field->name);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    /* Tsotchke-chan Invariant #2: volatile RMW on bitfield requires :side-effect-free-read */
    if (is_set && is_volatile && field->is_bitfield && !layout->side_effect_free_read) {
        vm_compile_error("volatile-field-set! on bitfield requires :side-effect-free-read on layout",
                         layout->name);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    /* Compute field_ptr = ptr-add(base_ptr, byte_offset + [index * elem_size]) */
    int saved_locals = c->n_locals;
    compile_expr(c, node->children[2], 0); /* base_ptr */
    add_operand_local(c);

    if (field->is_array && !allow_array_base_addr) {
        compile_expr(c, node->children[4], 0); /* index */
        add_operand_local(c);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)field->elem_size)));
        add_operand_local(c);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)field->byte_offset)));
        add_operand_local(c);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)field->array_count)));
        c->n_locals = saved_locals;
        chunk_emit(c, OP_NATIVE_CALL, 2934); /* bounds-checked layout array field ptr */
    } else {
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)field->byte_offset)));
        c->n_locals = saved_locals;
        chunk_emit(c, OP_NATIVE_CALL, 2914); /* vm_llmem_ptr_add(base_ptr, byte_off) -> field_ptr */
    }

    if (is_addr) {
        return;
    }

    uint64_t packed = vm_pack_layout_field_desc(field, is_volatile);

    if (!is_set) {
        int load_saved = c->n_locals;
        add_operand_local(c); /* field_ptr */
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)packed)));
        c->n_locals = load_saved;
        chunk_emit(c, OP_NATIVE_CALL, 2931); /* layout field load */
        return;
    }

    int store_saved = c->n_locals;
    add_operand_local(c); /* field_ptr */
    int val_idx = field->is_array ? 5 : 4;
    compile_expr(c, node->children[val_idx], 0); /* val */
    add_operand_local(c);
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)packed)));
    c->n_locals = store_saved;
    chunk_emit(c, OP_NATIVE_CALL, 2932); /* layout field store */
}

static void vm_compile_unsafe_asm(FuncChunk* c, Node* node) {
    if (!node || node->n_children < 4) {
        vm_compile_error("unsafe-asm requires return type, template string, and constraints string", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if (((node->n_children - 4) % 2) != 0) {
        vm_compile_error("unsafe-asm requires argument type/value pairs after constraints", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if (node->children[1]->type != N_SYMBOL || !node->children[1]->symbol[0]) {
        vm_compile_error("unsafe-asm expects a return type symbol", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    VmLowLevelType rty = VM_LLTYPE_INVALID;
    if (vm_llmem_parse_type(node->children[1]->symbol, true, &rty) != VM_LLMEM_OK) {
        vm_compile_error("unsafe-asm: unsupported return type", node->children[1]->symbol);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if (node->children[2]->type != N_STRING || node->children[3]->type != N_STRING) {
        vm_compile_error("unsafe-asm expects string literals for template and constraints", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    int num_args = (node->n_children - 4) / 2;
    if (num_args > 16) {
        vm_compile_error("unsafe-asm: too many arguments (max 16)", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    VmLowLevelType arg_types[16];
    for (int i = 0; i < num_args; i++) {
        Node* ty_node = node->children[4 + i * 2];
        if (!ty_node || ty_node->type != N_SYMBOL ||
            vm_llmem_parse_type(ty_node->symbol, false, &arg_types[i]) != VM_LLMEM_OK ||
            !vm_llmem_type_is_memory_scalar(arg_types[i])) {
            vm_compile_error("unsafe-asm: unsupported argument type",
                             (ty_node && ty_node->type == N_SYMBOL) ? ty_node->symbol : NULL);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
    }

    int saved_locals = c->n_locals;
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)rty)));
    add_operand_local(c);
    compile_packed_string_literal(c, node->children[2]->string_data ? node->children[2]->string_data : "",
                                  node->children[2]->string_len);
    add_operand_local(c);
    compile_packed_string_literal(c, node->children[3]->string_data ? node->children[3]->string_data : "",
                                  node->children[3]->string_len);
    add_operand_local(c);
    for (int i = 0; i < num_args; i++) {
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)arg_types[i])));
        add_operand_local(c);
        compile_expr(c, node->children[4 + i * 2 + 1], 0);
        add_operand_local(c);
    }
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)num_args)));
    c->n_locals = saved_locals;
    chunk_emit(c, OP_NATIVE_CALL, 2933);
}

static void compile_expr(FuncChunk* c, Node* node, int tail) {
    vm_strip_binding_annotations(node);
    compile_depth++;
    /* CODE nesting has a documented, configurable budget; DATA nesting has
     * none — the reader, quoted-datum emission and the runtime all carry
     * their own stack, so a million-level quoted datum goes through this
     * function at depth two.  The native-stack guard is consulted whatever
     * the budget is, so raising the budget cannot turn into a signal: this
     * pass still refuses, one frame before the bound.  Fail closed either
     * way: the subexpression emits no code, so no program may be produced. */
    {
        const size_t budget = eshkol_reader_max_pass_depth();
        if ((budget && (size_t)compile_depth > budget) || !eshkol_stack_headroom_ok()) {
            char message[320];
            eshkol_reader_depth_message("compiling a nested expression",
                                        budget ? budget : (size_t)compile_depth,
                                        message, sizeof(message));
            vm_compile_error("expression nesting too deep", message);
            compile_depth--;
            return;
        }
    }
    compile_expr_impl(c, node, tail);
    compile_depth--;
}

/** @brief Map a call head symbol (`+`/`add`/`tensor-add`/etc. and its
 *         sub/mul/div counterparts) to the corresponding GPU-dispatchable
 *         element-wise tensor-op native call ID, or -1 if @p fn isn't one
 *         of the recognized aliases. */
static int gpu_elementwise_native_id(Node* fn) {
    if (is_sym(fn, "+") || is_sym(fn, "add") || is_sym(fn, "add2") || is_sym(fn, "tensor-add")) return 441;
    if (is_sym(fn, "-") || is_sym(fn, "sub") || is_sym(fn, "sub2") || is_sym(fn, "tensor-sub")) return 442;
    if (is_sym(fn, "*") || is_sym(fn, "mul") || is_sym(fn, "mul2") || is_sym(fn, "tensor-mul")) return 443;
    if (is_sym(fn, "/") || is_sym(fn, "div") || is_sym(fn, "div2") || is_sym(fn, "tensor-div")) return 444;
    return -1;
}

/** @brief Map a call head symbol (`+`/`sum`/`tensor-sum`/etc. and its
 *         mean/max/min counterparts) to the corresponding GPU-dispatchable
 *         tensor-reduce native call ID, or -1 if @p fn isn't one of the
 *         recognized aliases. */
static int gpu_reduce_native_id(Node* fn) {
    if (is_sym(fn, "+") || is_sym(fn, "sum") || is_sym(fn, "tensor-sum") || is_sym(fn, "_tensor-reduce-sum")) return 457;
    if (is_sym(fn, "mean") || is_sym(fn, "tensor-mean") || is_sym(fn, "_tensor-reduce-mean")) return 458;
    if (is_sym(fn, "max") || is_sym(fn, "tensor-max") || is_sym(fn, "_tensor-reduce-max")) return 459;
    if (is_sym(fn, "min") || is_sym(fn, "tensor-min") || is_sym(fn, "_tensor-reduce-min")) return 460;
    return -1;
}


/* ═══ Extracted compilation sub-functions ═══ */

/** @brief Compile a `(cond clause...)` special form: chains
 *         JUMP_IF_FALSE tests through each `(test body...)` clause
 *         (with `else` always taken) to the matching consequent, whose
 *         last body expression is compiled in tail position when @p tail
 *         is set. Non-last body expressions are compiled and popped
 *         (implicit begin). */
static void compile_form_cond(FuncChunk* c, Node* node, int tail) {
    int* end_patches = (int*)calloc((size_t)node->n_children, sizeof(*end_patches));
    if (!end_patches) {
        vm_compile_error("cannot allocate cond branch targets", NULL);
        return;
    }
    int n_patches = 0;
    for (int i = 1; i < node->n_children; i++) {
        Node* clause = node->children[i];
        if (clause->type != N_LIST || clause->n_children < 1) continue;
        /* R7RS 4.2.1: a `(<test>)` clause with NO body evaluates to the TEST
         * VALUE when the test is truthy, and falls through when it is not.
         * These clauses used to be skipped outright by an `n_children < 2`
         * guard, so `(cond ((+ 1 2)) (else 'fail))` returned `fail` on the VM
         * and `3` natively — the whole point of the idiom, `(cond ((assoc k
         * alist)) (else ...))`, silently produced the wrong branch. */
        if (clause->n_children == 1 && !is_sym(clause->children[0], "else")) {
            compile_expr(c, clause->children[0], 0);   /* test -> TOS */
            chunk_emit(c, OP_DUP, 0);                  /* keep a copy       */
            int jfall = placeholder(c);                /* pops the copy     */
            end_patches[n_patches++] = placeholder(c);
            patch(c, jfall, OP_JUMP_IF_FALSE, c->code_len);
            chunk_emit(c, OP_POP, 0);                  /* falsy: discard it  */
            continue;
        }
        if (clause->n_children < 2) continue;
        if (is_sym(clause->children[0], "else")) {
            /* else clause — always taken */
            for (int j = 1; j < clause->n_children; j++) {
                if (j < clause->n_children - 1) { compile_expr(c, clause->children[j], 0); chunk_emit(c, OP_POP, 0); }
                else compile_expr(c, clause->children[j], tail);
            }
            end_patches[n_patches++] = placeholder(c);
            break;
        }
        /* R7RS 4.2.1 `(test => receiver)`: apply the receiver to the TEST's
         * value. The native backend has had this since
         * ControlFlowCodegen::codegenCond; the VM compiled `=>` as an
         * ordinary body expression, so `(cond ((assoc k al) => cdr))`
         * silently answered the receiver's own value instead of applying it.
         * Same DUP/JUMP_IF_FALSE shape as the no-body clause above.
         * (Ledger: SW-78.) */
        int is_arrow = (clause->n_children == 3 &&
                        clause->children[1]->type == N_SYMBOL &&
                        eshkol_syntax_base_is(clause->children[1]->symbol, "=>"));
        int saved_clause_locals = c->n_locals;

        /* Test → if false, jump to next clause */
        compile_expr(c, clause->children[0], 0);
        if (is_arrow) chunk_emit(c, OP_DUP, 0);
        /* `n_locals` is this compiler's stack-depth counter, so the slot
         * claimed here — test value on top, nothing emitted since — is the
         * frame offset that value already occupies. */
        int arrow_tmp = -1;
        if (is_arrow) arrow_tmp = add_temporary_local(c, "__cond_arrow_test__");
        int jnext = placeholder(c);
        if (is_arrow) {
            /* The receiver is evaluated only on the truthy path (R7RS), then
             * the test value is re-pushed on top of it so OP_CALL 1 reads
             * [.., receiver, argument]. Unlike the guard handler — where
             * OP_RETURN resets sp to fp-1 and swallows anything left below —
             * `cond` is an expression that must leave EXACTLY ONE value, so
             * the trailing OP_SET_LOCAL writes the result down over the stale
             * copy and pops, collapsing [.., test, result] to [.., result].
             * That collapse is also why this call is never OP_TAIL_CALL: a
             * tail call leaves the frame and the collapse would not run. */
            compile_expr(c, clause->children[2], 0);
            chunk_emit(c, OP_GET_LOCAL, arrow_tmp);
            chunk_emit(c, OP_CALL, 1);
            chunk_emit(c, OP_SET_LOCAL, arrow_tmp);
        } else {
            /* Body */
            for (int j = 1; j < clause->n_children; j++) {
                if (j < clause->n_children - 1) { compile_expr(c, clause->children[j], 0); chunk_emit(c, OP_POP, 0); }
                else compile_expr(c, clause->children[j], tail);
            }
        }
        end_patches[n_patches++] = placeholder(c); /* jump to end */
        patch(c, jnext, OP_JUMP_IF_FALSE, c->code_len);
        if (is_arrow) chunk_emit(c, OP_POP, 0); /* falsy: discard the copy */
        c->n_locals = saved_clause_locals;
    }
    chunk_emit(c, OP_VOID, 0); /* no clause matched */
    /* Patch all end jumps */
    for (int i = 0; i < n_patches; i++) patch(c, end_patches[i], OP_JUMP, c->code_len);
    free(end_patches);
}

/* The key is still at the top of the stack when a case clause matches. */
static void vm_compile_case_body(FuncChunk* c, Node* clause, int tail) {
    if (is_sym(clause->children[1], "=>")) {
        if (clause->n_children != 3) {
            vm_compile_error("case receiver requires one procedure", NULL);
            return;
        }
        const int saved_locals = c->n_locals;
        int key_slot = add_temporary_local(c, "__case_arrow_key__");
        compile_expr(c, clause->children[2], 0);
        chunk_emit(c, OP_GET_LOCAL, key_slot);
        chunk_emit(c, tail ? OP_TAIL_CALL : OP_CALL, 1);
        if (!tail) chunk_emit(c, OP_SET_LOCAL, key_slot);
        c->n_locals = saved_locals;
        return;
    }
    chunk_emit(c, OP_POP, 0);
    for (int i = 1; i < clause->n_children; ++i) {
        int last = i + 1 == clause->n_children;
        compile_expr(c, clause->children[i], last && tail);
        if (!last) chunk_emit(c, OP_POP, 0);
    }
}

/* Compile case with one evaluation of the key and eqv? on quoted datums. */
static void compile_form_case(FuncChunk* c, Node* node, int tail) {
    if (node->n_children < 2) {
        vm_compile_error("case requires a key", NULL);
        return;
    }
    int* end_patches = (int*)calloc((size_t)node->n_children, sizeof(*end_patches));
    if (!end_patches) {
        vm_compile_error("cannot allocate case branch targets", NULL);
        return;
    }
    int end_count = 0;
    compile_expr(c, node->children[1], 0);
    for (int i = 2; i < node->n_children; ++i) {
        Node* clause = node->children[i];
        if (clause->type != N_LIST || clause->n_children < 2) continue;
        Node* datums = clause->children[0];
        if (is_sym(datums, "else")) {
            vm_compile_case_body(c, clause, tail);
            end_patches[end_count++] = placeholder(c);
            break;
        }
        if (datums->type != N_LIST || datums->n_children == 0) continue;
        int* to_body = (int*)calloc((size_t)datums->n_children, sizeof(*to_body));
        if (!to_body) {
            vm_compile_error("cannot allocate case datum targets", NULL);
            free(end_patches);
            return;
        }
        for (int j = 0; j < datums->n_children; ++j) {
            chunk_emit(c, OP_DUP, 0);
            compile_quote(c, datums->children[j]);
            chunk_emit(c, OP_NATIVE_CALL, 133); /* eqv? */
            int next_datum = placeholder(c);
            to_body[j] = placeholder(c);
            patch(c, next_datum, OP_JUMP_IF_FALSE, c->code_len);
        }
        int next_clause = placeholder(c);
        for (int j = 0; j < datums->n_children; ++j) patch(c, to_body[j], OP_JUMP, c->code_len);
        free(to_body);
        vm_compile_case_body(c, clause, tail);
        end_patches[end_count++] = placeholder(c);
        patch(c, next_clause, OP_JUMP, c->code_len);
    }
    chunk_emit(c, OP_POP, 0);
    chunk_emit(c, OP_VOID, 0); /* no clause matched */
    for (int i = 0; i < end_count; ++i) patch(c, end_patches[i], OP_JUMP, c->code_len);
    free(end_patches);
}

/* `-D NAME[=VALUE]` contributes a feature identifier to cond-expand on the
 * VM path just as it does in the native parser. */
#if defined(__EMSCRIPTEN__) && defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
EM_JS(int, vm_browser_feature_defined, (const char* name), {
    var features = Module['eshkolDefines'], key = UTF8ToString(name);
    return Array.isArray(features) && features.some(function(value) {
        return typeof value === 'string' && value.split('=', 1)[0] === key;
    }) ? 1 : 0;
});
#endif

static int vm_command_line_feature_defined(const char* feature) {
#if defined(__EMSCRIPTEN__) && defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
    if (feature && *feature && vm_browser_feature_defined(feature)) return 1;
#endif
    const char* encoded = getenv("ESHKOL_COMMAND_DEFINES");
    if (!encoded || !*encoded || !feature || !*feature) return 0;
    const size_t wanted = strlen(feature);
    const char* p = encoded;
    while (*p) {
        const char* end = strchr(p, ',');
        size_t length = end ? (size_t)(end - p) : strlen(p);
        const char* equals = (const char*)memchr(p, '=', length);
        if (equals) length = (size_t)(equals - p);
        if (length == wanted && strncmp(p, feature, wanted) == 0) return 1;
        if (!end) break;
        p = end + 1;
    }
    return 0;
}

static int vm_library_name_from_datum(const Node*, char*, size_t);
static int vm_unit_library_defined(const char*);
static void vm_source_base_dir(const char*, char*, size_t);

static int vm_cond_expand_library(const Node* datum) {
    char name[VM_MAX_MODULE_PATH], path[VM_MAX_MODULE_PATH];
    if (!vm_library_name_from_datum(datum, name, sizeof(name)) || !eshkol_module_name_allowed(name))
        return 0;
    if (vm_unit_library_defined(name) || eshkol_stdlib_module_path(name)) return 1;
#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES) && !defined(ESHKOL_VM_TEST_MODULES)
    char* source = vm_guest_module_source(name, g_compiler_ctx.source_path, path, sizeof(path));
    int present = source != NULL;
    free(source);
    return present;
#else
#ifndef ESHKOL_VM_WASM
    if (vm_embed_active && vm_embed_active->executing) return 0;
#endif
    char base[VM_MAX_MODULE_PATH];
    vm_source_base_dir(g_compiler_ctx.source_path, base, sizeof(base));
    return eshkol_resolve_module_source_path_c(name, base, NULL, path, sizeof(path));
#endif
}

static int vm_cond_expand_requirement(Node* requirement) {
    if (!requirement) return 0;
    if (requirement->type == N_SYMBOL) {
        if (vm_command_line_feature_defined(requirement->symbol)) return 1;
        for (const char* const* it = eshkol_cond_expand_features; *it; ++it)
            if (eshkol_syntax_base_is(requirement->symbol, *it)) return 1;
        return 0;
    }
    if (requirement->type != N_LIST || requirement->n_children < 1) return 0;
    Node* head = requirement->children[0];
    if (is_sym(head, "library") && requirement->n_children == 2)
        return vm_cond_expand_library(requirement->children[1]);
    if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "and")) {
        for (int i = 1; i < requirement->n_children; ++i)
            if (!vm_cond_expand_requirement(requirement->children[i])) return 0;
        return 1;
    }
    if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "or")) {
        for (int i = 1; i < requirement->n_children; ++i)
            if (vm_cond_expand_requirement(requirement->children[i])) return 1;
        return 0;
    }
    if (head->type == N_SYMBOL && eshkol_syntax_base_is(head->symbol, "not"))
        return requirement->n_children == 2 &&
               !vm_cond_expand_requirement(requirement->children[1]);
    return 0;
}

static int vm_cond_expand_clause_matches(Node* requirement, int is_else) {
    return is_else || vm_cond_expand_requirement(requirement);
}

static void compile_form_cond_expand(FuncChunk* c, Node* node, int tail) {
    for (int i = 1; i < node->n_children; ++i) {
        Node* clause = node->children[i];
        if (!clause || clause->type != N_LIST || clause->n_children < 1) continue;
        Node* requirement = clause->children[0];
        int is_else = is_sym(requirement, "else");
        if (!vm_cond_expand_clause_matches(requirement, is_else)) continue;
        if (clause->n_children == 1) {
            chunk_emit(c, OP_VOID, 0);
        } else if (vm_at_top_level(c)) {
            int before = c->n_locals;
            vm_compile_toplevel_sequence(c, clause, 1);
            vm_end_toplevel_sequence(c, before);
        } else {
            for (int j = 1; j < clause->n_children; ++j) {
                int last = j == clause->n_children - 1;
                int before = c->n_locals;
                compile_expr(c, clause->children[j], last && tail);
                if (!last && c->n_locals == before) chunk_emit(c, OP_POP, 0);
                if (last && c->n_locals != before) chunk_emit(c, OP_VOID, 0);
            }
        }
        return;
    }
    chunk_emit(c, OP_VOID, 0);
}

/**
 * @brief Reports whether @p name is a library this compilation unit has
 *        already defined with `define-library`.
 *
 * R7RS-small 5.6.1: a `define-library` form defines its library for the forms
 * that follow it, so an import of such a name must resolve from the unit and
 * never from the filesystem.  Being *compiled* is what makes a library
 * resolvable, which is also what makes an import written above its
 * `define-library` correctly fail to find it.
 */
/* A compile-time defect the VM must not run past.
 *
 * The VM's ordinary diagnostics are warnings (an unbound name is reported and
 * the program still runs), which is exactly how an `import` written above its
 * `define-library` could produce a program that ran and answered while the
 * native lanes refused to compile it at all.  This flag is the fail-closed
 * signal for that class: both drivers check it after compiling and refuse to
 * execute or to emit bytecode. */
static int g_vm_compile_failed = 0;

/**
 * @brief Reports a fatal compile-time defect and arms the fail-closed flag.
 *
 * @param message  the defect, one line.
 * @param detail   optional second line naming the rule that was broken;
 *                 may be NULL.
 */
static void vm_compile_error(const char* message, const char* detail) {
    fprintf(stderr, "ERROR: %s\n", message ? message : "compilation failed");
    if (detail && *detail) fprintf(stderr, "ERROR:   %s\n", detail);
    g_vm_compile_failed = 1;
}

/** @return nonzero when this compilation hit a fatal defect. */
static int vm_compile_failed(void) { return g_vm_compile_failed; }

/** @brief Clears the fail-closed flag at the start of a compilation. */
static void vm_clear_compile_failure(void) { g_vm_compile_failed = 0; }

/** @brief Find simple top-level value definitions whose locations are
 *         mutated anywhere in @p source.
 *
 * Guard handlers are compiler-generated closures, so a mutation performed in
 * a guard clause is a capture even though the source contains no explicit
 * lambda around it. The source runner boxes these locations before compiling;
 * the ESKB emitter must make the same decision before its form-by-form pass or
 * serialized bytecode silently loses the clause's write (SW-85/SW-85b).
 */
/* The table of boxed top-level names a driver is holding. Its entries are
 * pool names, so the name-pool sweep has to see them as roots for as long as
 * the driver uses the table (vm_names_reclaim). */
static const char** g_vm_boxed_names = NULL;
static int g_vm_n_boxed_names = 0;

/** @brief Publish @p names as the boxed top-level name table in use, or clear
 *         it with a NULL table once the driver is done with it. */
static void vm_set_boxed_toplevel_names(const char** names, int n) {
    g_vm_boxed_names = names;
    g_vm_n_boxed_names = names ? n : 0;
}

static const char** vm_prescan_boxed_toplevel_names(const char* source,
                                                    int* n_out) {
    *n_out = 0;
    if (!source) return NULL;

    int n_forms = 0;
    Node** forms = vm_parse_source_forms(source, &n_forms);
    const char** names = (const char**)malloc(
        (size_t)(n_forms > 0 ? n_forms : 1) * sizeof(*names));
    if (!names) {
        vm_compile_error("cannot allocate the boxed top-level name table", NULL);
        vm_free_source_forms(forms, n_forms);
        return NULL;
    }

    int n_names = 0;
    for (int i = 0; i < n_forms; ++i) {
        Node* form = forms[i];
        if (!form || form->type != N_LIST || form->n_children < 3 ||
            form->children[0]->type != N_SYMBOL ||
            !eshkol_syntax_base_is(form->children[0]->symbol, "define") ||
            form->children[1]->type != N_SYMBOL)
            continue;
        const char* name = form->children[1]->symbol;
        int has_set = 0;
        for (int j = 0; j < n_forms && !has_set; ++j)
            has_set = scan_for_set(forms[j], name);
        if (has_set) {
            names[n_names] = vm_name_keep(name);
            n_names++;
        }
    }

    vm_free_source_forms(forms, n_forms);
    *n_out = n_names;
    vm_set_boxed_toplevel_names(names, n_names);
    return names;
}

/* Libraries this compilation unit defines somewhere BELOW the point currently
 * being compiled.  Populated before compilation begins, and emptied name by
 * name as each `define-library` is reached, so whatever is still listed when
 * an import fails is precisely the set of libraries that exist in this unit
 * but are written after the import — the forward reference R7RS-small 5.6.1
 * forbids.  Mirrors library_registry::planUnit() on the native side. */
static const char* g_vm_planned_libraries[64];
static int g_vm_n_planned_libraries = 0;

static void vm_clear_planned_libraries(void) { g_vm_n_planned_libraries = 0; }

static void vm_add_planned_library(const char* name) {
    if (!name || !*name || g_vm_n_planned_libraries >= 64) return;
    for (int i = 0; i < g_vm_n_planned_libraries; i++)
        if (strcmp(g_vm_planned_libraries[i], name) == 0) return;
    g_vm_planned_libraries[g_vm_n_planned_libraries] = vm_name_keep(name);
    g_vm_n_planned_libraries++;
}

static int vm_library_planned_later(const char* name) {
    if (!name) return 0;
    for (int i = 0; i < g_vm_n_planned_libraries; i++)
        if (strcmp(g_vm_planned_libraries[i], name) == 0) return 1;
    return 0;
}

static void vm_drop_planned_library(const char* name) {
    for (int i = 0; i < g_vm_n_planned_libraries; i++) {
        if (strcmp(g_vm_planned_libraries[i], name) != 0) continue;
        for (int j = i + 1; j < g_vm_n_planned_libraries; j++)
            g_vm_planned_libraries[j - 1] = g_vm_planned_libraries[j];
        g_vm_n_planned_libraries--;
        return;
    }
}

static int vm_unit_library_index(const char* name) {
    if (!name) return -1;
    for (int i = 0; i < g_compiler_ctx.n_unit_libraries; i++) {
        if (strcmp(g_compiler_ctx.unit_libraries[i].name, name) == 0) return i;
    }
    return -1;
}

static int vm_unit_library_defined(const char* name) {
    return vm_unit_library_index(name) >= 0;
}


typedef struct {
    const char* alias;
    const char* target;
} VmImportBinding;

static VmImportBinding g_vm_import_bindings[256];
static int g_vm_n_import_bindings = 0;

static void vm_clear_import_bindings(void) { g_vm_n_import_bindings = 0; }

static void vm_register_import_binding(const char* alias, const char* target) {
    if (!alias || !*alias || !target || !*target || strcmp(alias, target) == 0) return;
    for (int i = 0; i < g_vm_n_import_bindings; ++i) {
        if (strcmp(g_vm_import_bindings[i].alias, alias) == 0) {
            g_vm_import_bindings[i].target = vm_name_keep(target);
            return;
        }
    }
    if (g_vm_n_import_bindings >= 256) return;
    g_vm_import_bindings[g_vm_n_import_bindings].alias = vm_name_keep(alias);
    g_vm_import_bindings[g_vm_n_import_bindings].target = vm_name_keep(target);
    g_vm_n_import_bindings++;
}

static const char* vm_import_target(const char* name) {
    if (!name) return NULL;
    for (int i = 0; i < g_vm_n_import_bindings; ++i)
        if (strcmp(g_vm_import_bindings[i].alias, name) == 0)
            return g_vm_import_bindings[i].target;
    return NULL;
}

static void vm_source_base_dir(const char* source_path, char* out, size_t out_size) {
    if (!out || out_size == 0) return;
    strncpy(out, source_path && *source_path ? source_path : ".", out_size - 1);
    out[out_size - 1] = '\0';
    char* slash = strrchr(out, '/');
#ifdef _WIN32
    char* backslash = strrchr(out, '\\');
    if (!slash || (backslash && backslash > slash)) slash = backslash;
#endif
    if (!slash) strncpy(out, ".", out_size - 1);
    else if (slash == out) slash[1] = '\0';
    else *slash = '\0';
    out[out_size - 1] = '\0';
}

static char* vm_read_include_source(const char* name, char* path, size_t capacity) {
#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES) && !defined(ESHKOL_VM_TEST_MODULES)
    return vm_guest_source(name, g_compiler_ctx.source_path, path, capacity);
#else
#ifndef ESHKOL_VM_WASM
    if (vm_embed_active) return NULL;
#endif
    FILE* stream = NULL;
    char directory[VM_MAX_MODULE_PATH];
    vm_source_base_dir(g_compiler_ctx.source_path, directory, sizeof(directory));
    if (name[0] != '/' && name[0] != '\\' && !(name[0] && name[1] == ':')) {
        int length = snprintf(path, capacity, "%s/%s", directory, name);
        if (length >= 0 && (size_t)length < capacity) stream = fopen(path, "rb");
    }
    if (!stream) {
        if (strlen(name) >= capacity) return NULL;
        strcpy(path, name);
        stream = fopen(path, "rb");
    }
    if (!stream) return NULL;
    char* source = NULL;
    if (fseek(stream, 0, SEEK_END) == 0) {
        long bytes = ftell(stream);
        if (bytes >= 0 && (uintmax_t)bytes < SIZE_MAX && fseek(stream, 0, SEEK_SET) == 0) {
            source = (char*)malloc((size_t)bytes + 1);
            if (source) {
                if (fread(source, 1, (size_t)bytes, stream) == (size_t)bytes &&
                    !memchr(source, 0, (size_t)bytes)) {
                    source[bytes] = 0;
                } else {
                    free(source);
                    source = NULL;
                }
            }
        }
    }
    fclose(stream);
    return source;
#endif
}

static void vm_compile_include(FuncChunk* c, Node* form, int tail) {
    if (form->n_children < 2) {
        vm_compile_error("include requires at least one source path", NULL);
        return;
    }
    const int top = vm_at_top_level(c), locals_before = c->n_locals;
    for (int i = 1; i < form->n_children; ++i) {
        Node* filename = form->children[i];
        if (filename->type != N_STRING || !filename->string_data || !filename->string_len ||
            memchr(filename->string_data, 0, (size_t)filename->string_len)) {
            vm_compile_error("include path must be a nonempty string literal", NULL);
            return;
        }
        char canonical[VM_MAX_MODULE_PATH];
        char* source = vm_read_include_source(filename->string_data, canonical, sizeof(canonical));
        if (!source) {
            vm_compile_error("include source is unavailable", filename->string_data);
            return;
        }
        if (!vm_reader_source_within_cap(source)) { free(source); return; }
        const char *saved_source = src_ptr, *saved_path = g_compiler_ctx.source_path;
        const int saved_fold = g_compiler_ctx.fold_case_symbols;
        g_compiler_ctx.source_path = canonical;
        g_compiler_ctx.fold_case_symbols = is_sym(form->children[0], "include-ci");
        src_ptr = source;
        Node* body = make_node(N_LIST);
        Node* head = make_symbol_node("begin");
        add_child(body, head);
        if (!body || body->n_children == 0) {
            free_node(head);
            vm_compile_error("cannot allocate include body", canonical);
        }
        while (!vm_compile_failed()) {
            skip_ws();
            if (!*src_ptr) break;
            Node* expr = parse_sexp();
            if (!expr) { vm_compile_error("invalid included source", canonical); break; }
            int previous = body->n_children;
            add_child(body, expr);
            if (body->n_children == previous) {
                free_node(expr);
                vm_compile_error("cannot retain included form", canonical);
                break;
            }
        }
        const int last = i + 1 == form->n_children;
        if (!vm_compile_failed()) {
            if (body->n_children == 1) chunk_emit(c, OP_VOID, 0);
            else if (top) vm_compile_toplevel_sequence(c, body, 1);
            else compile_expr(c, body, last && tail);
            if (!last) chunk_emit(c, OP_POP, 0);
        }
        free_node(body);
        src_ptr = saved_source;
        g_compiler_ctx.source_path = saved_path;
        g_compiler_ctx.fold_case_symbols = saved_fold;
        free(source);
        if (vm_compile_failed()) return;
    }
    if (top) vm_end_toplevel_sequence(c, locals_before);
}

static int vm_collect_module_exports(const char* source, const char** exports, int max_exports) {
    if (!source || !exports || max_exports <= 0) return 0;
    const char* saved = src_ptr;
    src_ptr = source;
    int count = 0;
    while (count < max_exports) {
        skip_ws();
        if (!*src_ptr) break;
        Node* form = parse_sexp();
        if (!form) break;
        if (form->type == N_LIST && form->n_children >= 2 && form->children[0]->type == N_SYMBOL) {
            const char* head = form->children[0]->symbol;
            if (strcmp(head, "provide") == 0 || strcmp(head, "export") == 0) {
                for (int i = 1; i < form->n_children && count < max_exports; ++i)
                    if (form->children[i]->type == N_SYMBOL) {
                        exports[count] = vm_name_keep(form->children[i]->symbol);
                        count++;
                    }
            } else if (strcmp(head, "define") == 0) {
                const Node* name = form->children[1];
                if (name->type == N_SYMBOL) {
                    exports[count] = vm_name_keep(name->symbol);
                    count++;
                } else if (name->type == N_LIST && name->n_children > 0 &&
                           name->children[0]->type == N_SYMBOL) {
                    exports[count] = vm_name_keep(name->children[0]->symbol);
                    count++;
                }
            }
        }
        free_node(form);
    }
    src_ptr = saved;
    return count;
}

/**
 * @brief Records @p name as a library defined by this compilation unit,
 *        together with the union of its `export` clauses.
 *
 * A repeated `define-library` for the same name re-establishes it, matching
 * the native registry's last-definition-wins rule.
 */
static void vm_unit_library_define(const char* name,
                                   const char* const* exports, int n_exports) {
    if (!name || !*name) return;
    int idx = vm_unit_library_index(name);
    if (idx < 0) {
        if (g_compiler_ctx.n_unit_libraries >= 64) return;
        idx = g_compiler_ctx.n_unit_libraries++;
        g_compiler_ctx.unit_libraries[idx].name = vm_name_keep(name);
    }
    g_compiler_ctx.unit_libraries[idx].n_exports = 0;
    for (int i = 0; i < n_exports && i < 64; i++) {
        g_compiler_ctx.unit_libraries[idx].exports[i] = vm_name_keep(exports[i]);
        g_compiler_ctx.unit_libraries[idx].n_exports++;
    }
}

/* A file-backed `provide` is the native module spelling, while an inline
 * `define-library` records exports in the R7RS spelling. Remember the module's
 * public names after it is loaded so a later import modifier can build the
 * same aliases regardless of which spelling supplied the module. */
static int vm_collect_module_form_exports(Node** forms, int n_forms,
                                     const char** exports, int max_exports) {
    int n_exports = 0;
    if (!forms || !exports || max_exports <= 0) return 0;
    for (int i = 0; i < n_forms && n_exports < max_exports; i++) {
        Node* form = forms[i];
        if (!form || form->type != N_LIST || form->n_children < 1 ||
            form->children[0]->type != N_SYMBOL) continue;
        const char* head = form->children[0]->symbol;
        int first = 1;
        if (strcmp(head, "define-library") == 0) {
            for (int d = 2; d < form->n_children; d++) {
                Node* clause = form->children[d];
                if (!clause || clause->type != N_LIST || clause->n_children < 1 ||
                    clause->children[0]->type != N_SYMBOL ||
                    !eshkol_syntax_base_is(clause->children[0]->symbol, "export")) continue;
                for (int e = 1; e < clause->n_children && n_exports < max_exports; e++) {
                    if (clause->children[e]->type != N_SYMBOL) continue;
                    exports[n_exports] = vm_name_keep(clause->children[e]->symbol);
                    n_exports++;
                }
            }
            continue;
        }
        if (strcmp(head, "provide") != 0 && strcmp(head, "export") != 0) continue;
        for (int e = first; e < form->n_children && n_exports < max_exports; e++) {
            if (form->children[e]->type != N_SYMBOL) continue;
            exports[n_exports] = vm_name_keep(form->children[e]->symbol);
            n_exports++;
        }
    }
    return n_exports;
}

/**
 * @brief Joins an R7RS library-name datum into the dotted module name the
 *        rest of the module machinery speaks.
 *
 * `(smoke v1_3)` becomes `smoke.v1_3`, matching what the native front end's
 * parse_r7rs_library_name() produces, so both back ends resolve the same
 * library to the same file (`smoke/v1_3.esk`) when it is not in this unit.
 * R7RS permits exact non-negative integers as name components, so an integer
 * literal is joined by its written value.
 *
 * The joined name is then mapped through the shared built-in library table
 * (inc/eshkol/builtin_libraries.h) — the SAME table the native front end
 * consults in join_r7rs_library_name(). Without that step `(import (scheme
 * base) …)` reached vm_compile_module_by_name() as the dotted name
 * `scheme.base`, which has no source file, and the VM refused a program the
 * native engine runs.
 *
 * @return 1 on success, 0 if @p datum is not a well-formed library name.
 */
static int vm_library_name_from_datum(const Node* datum, char* out, size_t out_size) {
    if (!datum || !out || out_size == 0) return 0;
    if (datum->type != N_LIST || datum->n_children < 1) return 0;
    out[0] = '\0';
    size_t used = 0;
    for (int i = 0; i < datum->n_children; i++) {
        const Node* part = datum->children[i];
        char number[32];
        const char* piece;
        if (part->type == N_SYMBOL) {
            piece = part->symbol;
        } else if (part->type == N_NUMBER && part->is_int && part->ival >= 0) {
            snprintf(number, sizeof(number), "%lld", (long long)part->ival);
            piece = number;
        } else {
            return 0;
        }
        size_t need = strlen(piece) + (i > 0 ? 1 : 0);
        if (used + need + 1 > out_size) return 0;
        if (i > 0) out[used++] = '.';
        memcpy(out + used, piece, strlen(piece));
        used += strlen(piece);
        out[used] = '\0';
    }
    if (used == 0) return 0;
    const char* builtin = eshkol_builtin_library_module(out);
    if (builtin) {
        size_t builtin_len = strlen(builtin);
        if (builtin_len + 1 > out_size) return 0;
        memcpy(out, builtin, builtin_len + 1);
    }
    return 1;
}

/**
 * @brief Notes every `define-library` in @p forms that has not been compiled
 *        yet, so an import above one can be reported as the forward reference
 *        it is rather than as a missing file.
 */
static void vm_plan_unit_libraries(Node* const* forms, int n_forms) {
    vm_clear_planned_libraries();
    if (!forms) return;
    for (int i = 0; i < n_forms; i++) {
        const Node* f = forms[i];
        if (!f || f->type != N_LIST || f->n_children < 2) continue;
        if (f->children[0]->type != N_SYMBOL) continue;
        if (!eshkol_syntax_base_is(f->children[0]->symbol, "define-library")) continue;
        char name[256];
        if (!vm_library_name_from_datum(f->children[1], name, sizeof(name))) continue;
        if (vm_unit_library_defined(name)) continue;
        vm_add_planned_library(name);
    }
}

/**
 * @brief vm_plan_unit_libraries() for a driver with no parsed top-level array:
 *        parses @p source into throw-away forms just to note the library names.
 *
 * The parser has no registration side effects, so reading the source twice is
 * safe — the same argument vm_prescan_redefined_toplevel_names() relies on.
 */
static void vm_prescan_unit_libraries(const char* source) {
    vm_clear_planned_libraries();
    if (!source) return;

    int n_forms = 0;
    Node** forms = vm_parse_source_forms(source, &n_forms);
    vm_plan_unit_libraries(forms, n_forms);
    vm_free_source_forms(forms, n_forms);
}

/**
 * @brief Peels the R7RS import-set wrappers off @p set and returns the
 *        library-name datum underneath.
 *
 * `(only (m) a)`, `(except (m) a)`, `(prefix (m) p:)` and `(rename (m) (a b))`
 * all name a library in their second position; anything else IS the library
 * name.  The VM has no per-module visibility boundary — every top-level
 * binding is a global of the one unit — so the filters themselves are not
 * lowered here; what matters for resolution is which library is named.
 */
static const Node* vm_import_set_library_datum(const Node* set) {
    if (!set || set->type != N_LIST || set->n_children < 1) return set;
    const Node* head = set->children[0];
    if (head->type == N_SYMBOL && set->n_children >= 2 &&
        (eshkol_syntax_base_is(head->symbol, "only") || eshkol_syntax_base_is(head->symbol, "except") ||
         eshkol_syntax_base_is(head->symbol, "prefix") || eshkol_syntax_base_is(head->symbol, "rename"))) {
        return vm_import_set_library_datum(set->children[1]);
    }
    return set;
}

static int vm_private_name_contains(const char* const* private_names, int count,
                                    const char* name) {
    if (!name) return 0;
    for (int i = 0; i < count; ++i)
        if (strcmp(private_names[i], name) == 0) return 1;
    return 0;
}

static int vm_bound_name_contains(const char* const* bound, int count,
                                 const char* name) {
    if (!name) return 0;
    for (int i = 0; i < count; ++i)
        if (strcmp(bound[i], name) == 0) return 1;
    return 0;
}

/* `__<module, dots as underscores>__<name>`, of any length, interned. */
static const char* vm_mangled_private_name(const char* name, const char* module_name) {
    char* module = strdup(module_name ? module_name : "");
    if (!module) return vm_name_keep(name);
    for (char* p = module; *p; ++p) if (*p == '.') *p = '_';
    const char* mangled = vm_name_keepf("__%s__%s", module, name);
    free(module);
    return mangled;
}

static void vm_mangle_private_name(Node* node, const char* module_name) {
    macro_node_set_symbol(node, vm_mangled_private_name(node->symbol, module_name));
}

/* Rename references to a module-private top-level binding while preserving
 * lexical parameters and let bindings. Quoted data is never a variable
 * reference and is therefore intentionally left unchanged. */
static void vm_mangle_private_node(Node* node, const char* module_name,
                                   const char* const* private_names, int n_private,
                                   const char* const* bound, int n_bound) {
    if (!node) return;
    if (node->type == N_SYMBOL) {
        if (vm_private_name_contains(private_names, n_private, node->symbol) &&
            !vm_bound_name_contains(bound, n_bound, node->symbol)) {
            vm_mangle_private_name(node, module_name);
        }
        return;
    }
    if (node->type != N_LIST || node->n_children == 0) return;
    if (is_sym(node->children[0], "quote") ||
        is_sym(node->children[0], "quasiquote")) return;

    if (is_sym(node->children[0], "lambda") && node->n_children >= 3) {
        const char* next_bound[64];
        int next_count = n_bound;
        for (int i = 0; i < n_bound && i < 64; ++i) next_bound[i] = bound[i];
        Node* params = node->children[1];
        if (params->type == N_LIST) {
            for (int i = 0; i < params->n_children && next_count < 64; ++i) {
                if (params->children[i]->type == N_SYMBOL)
                    next_bound[next_count++] = params->children[i]->symbol;
            }
        }
        for (int i = 2; i < node->n_children; ++i)
            vm_mangle_private_node(node->children[i], module_name,
                                   private_names, n_private,
                                   next_bound, next_count);
        return;
    }

    if ((is_sym(node->children[0], "let") ||
         is_sym(node->children[0], "let*") ||
         is_sym(node->children[0], "letrec") ||
         is_sym(node->children[0], "letrec*")) && node->n_children >= 3) {
        const char* next_bound[64];
        int next_count = n_bound;
        for (int i = 0; i < n_bound && i < 64; ++i) next_bound[i] = bound[i];
        Node* bindings = node->children[1];
        if (bindings->type == N_LIST) {
            for (int i = 0; i < bindings->n_children; ++i) {
                Node* binding = bindings->children[i];
                if (binding->type != N_LIST || binding->n_children < 2) continue;
                vm_mangle_private_node(binding->children[1], module_name,
                                       private_names, n_private, bound, n_bound);
                if (binding->children[0]->type == N_SYMBOL && next_count < 64)
                    next_bound[next_count++] = binding->children[0]->symbol;
            }
        }
        for (int i = 2; i < node->n_children; ++i)
            vm_mangle_private_node(node->children[i], module_name,
                                   private_names, n_private,
                                   next_bound, next_count);
        return;
    }

    for (int i = 0; i < node->n_children; ++i)
        vm_mangle_private_node(node->children[i], module_name,
                               private_names, n_private, bound, n_bound);
}

static void vm_mangle_module_form(Node* form, const char* module_name,
                                  const char* const* private_names, int n_private) {
    if (!form || form->type != N_LIST || form->n_children < 1) return;
    if (is_sym(form->children[0], "define-syntax") && form->n_children >= 3) {
        /* Syntax-rules stores its template as ordinary Node data, but that
         * data is later copied into the macro registry. Visit only rule
         * templates explicitly so a private binding captured by an exported
         * macro is qualified before the registry receives its copy. Pattern
         * identifiers are not references and must remain unchanged. */
        Node* syntax_rules = form->children[2];
        if (syntax_rules->type == N_LIST && syntax_rules->n_children >= 3) {
            for (int i = 2; i < syntax_rules->n_children; ++i) {
                Node* rule = syntax_rules->children[i];
                if (rule->type == N_LIST && rule->n_children >= 2)
                    vm_mangle_private_node(rule->children[1], module_name,
                                           private_names, n_private, NULL, 0);
            }
        }
        return;
    }
    if (is_sym(form->children[0], "define") && form->n_children >= 3) {
        Node* name = form->children[1];
        if (name->type == N_SYMBOL &&
            vm_private_name_contains(private_names, n_private, name->symbol)) {
            vm_mangle_private_name(name, module_name);
        }
        if (name->type == N_LIST && name->n_children >= 1) {
            Node* function_name = name->children[0];
            if (function_name->type == N_SYMBOL &&
                vm_private_name_contains(private_names, n_private, function_name->symbol))
                vm_mangle_private_name(function_name, module_name);
            const char* bound[64];
            int n_bound = 0;
            for (int i = 1; i < name->n_children && n_bound < 64; ++i)
                if (name->children[i]->type == N_SYMBOL)
                    bound[n_bound++] = name->children[i]->symbol;
            int body_start = 2;
            if (form->n_children >= 4 && is_sym(form->children[2], ":")) body_start = 4;
            for (int i = body_start; i < form->n_children; ++i)
                vm_mangle_private_node(form->children[i], module_name,
                                       private_names, n_private, bound, n_bound);
            return;
        }
        vm_mangle_private_node(form->children[2], module_name,
                               private_names, n_private, NULL, 0);
        return;
    }
    vm_mangle_private_node(form, module_name, private_names, n_private, NULL, 0);
}

/* Tracks every module-private (and public) top-level binding seen while
 * compiling one unit, so an unqualified reference to a private name from
 * outside its own module can be rejected instead of silently resolving.
 * This used to be a hard-capped `char[256][128]`: a program whose required
 * modules declare more than 256 private bindings in total (stdlib pulling
 * in enough library modules gets there long before any single module does)
 * silently stopped REGISTERING new private names past the cap --
 * `vm_register_private_import` just returned -- while compilation itself
 * kept going. The privacy check in `vm_private_import_matches_unqualified`
 * only rejects names it finds registered, so a private binding registered
 * after the 256th was never mangled and a foreign reference to it read as
 * an ordinary (accepted, warning-only) undefined variable instead of the
 * fatal privacy violation it should have been -- a silent-wrong hole, not a
 * loud one. These grow instead of capping. */
static const char** g_vm_private_imports = NULL;
static int g_vm_n_private_imports = 0;
static int g_vm_private_imports_capacity = 0;
static const char** g_vm_public_imports = NULL;
static int g_vm_n_public_imports = 0;
static int g_vm_public_imports_capacity = 0;

/* Doubles (or, from empty, seeds to 256) a `char[*][128]` import table.
 * On allocation failure the table/capacity are left unchanged; every caller
 * re-checks `count < capacity` immediately afterward, so an OOM degrades to
 * the historical silent-drop-past-the-cap behavior instead of a crash. */
static void vm_grow_import_table(const char*** table, int* capacity) {
    int new_capacity = (*capacity == 0) ? 256 : (*capacity * 2);
    const char** grown = (const char**)vm_process_realloc((void*)*table,
                                                         (size_t)new_capacity * sizeof(*grown));
    if (!grown) return;
    *table = grown;
    *capacity = new_capacity;
}

static void vm_register_private_import(const char* name) {
    if (!name || !*name) return;
    if (vm_private_name_contains((const char* const*)g_vm_private_imports,
                                 g_vm_n_private_imports, name)) return;
    if (g_vm_n_private_imports >= g_vm_private_imports_capacity)
        vm_grow_import_table(&g_vm_private_imports, &g_vm_private_imports_capacity);
    if (g_vm_n_private_imports >= g_vm_private_imports_capacity) return;
    g_vm_private_imports[g_vm_n_private_imports] = vm_name_keep(name);
    g_vm_n_private_imports++;
}

static int vm_private_import_matches_unqualified(const char* name) {
    if (!name || !*name) return 0;
    for (int i = 0; i < g_vm_n_public_imports; ++i)
        if (strcmp(g_vm_public_imports[i], name) == 0) return 0;
    const char* suffix = vm_name_keepf("__%s", name);
    for (int i = 0; i < g_vm_n_private_imports; ++i) {
        size_t length = strlen(g_vm_private_imports[i]);
        size_t suffix_length = strlen(suffix);
        if (length >= suffix_length &&
            strcmp(g_vm_private_imports[i] + length - suffix_length, suffix) == 0)
            return 1;
    }
    return 0;
}

static void vm_register_public_import(const char* name) {
    if (!name || !*name) return;
    for (int i = 0; i < g_vm_n_public_imports; ++i)
        if (strcmp(g_vm_public_imports[i], name) == 0) return;
    if (g_vm_n_public_imports >= g_vm_public_imports_capacity)
        vm_grow_import_table(&g_vm_public_imports, &g_vm_public_imports_capacity);
    if (g_vm_n_public_imports >= g_vm_public_imports_capacity) return;
    g_vm_public_imports[g_vm_n_public_imports] = vm_name_keep(name);
    g_vm_n_public_imports++;
}
static int vm_loaded_module_index(const char* path) {
    if (!path) return -1;
    for (int i = 0; i < g_compiler_ctx.n_loaded; ++i)
        if (strcmp(g_compiler_ctx.loaded_modules[i], path) == 0) return i;
    return -1;
}

/* Add a canonical module path exactly once. A full path is part of the cache
 * key, and capacity exhaustion is a compile error rather than a fail-open
 * duplicate load. */
static int vm_track_loaded_module(const char* path) {
    if (vm_loaded_module_index(path) >= 0) return 0;
    if (g_compiler_ctx.n_loaded >= VM_MAX_LOADED_MODULES) {
        vm_compile_error("module load graph exceeds the VM module-cache limit",
                         "refusing to continue because duplicate/cyclic loads "
                         "could no longer be detected");
        return -1;
    }
    strncpy(g_compiler_ctx.loaded_modules[g_compiler_ctx.n_loaded], path,
            VM_MAX_MODULE_PATH - 1);
    g_compiler_ctx.loaded_modules[g_compiler_ctx.n_loaded][VM_MAX_MODULE_PATH - 1] = '\0';
    g_compiler_ctx.n_loaded++;
    return 1;
}

#ifndef ESHKOL_VM_NO_DISASM
/* Seed the load cache with the entry source itself. This closes the cycle
 * where a loaded module refers back to the program that started compilation. */
static void vm_seed_entry_module_path(const char* source_path) {
    if (!source_path || !*source_path || source_path[0] == '<') return;
    char path[VM_MAX_MODULE_PATH];
    if (eshkol_canonical_source_file_c(source_path, path, sizeof(path)))
        (void)vm_track_loaded_module(path);
}
#else
static void vm_seed_entry_module_path(const char* source_path) {
    (void)source_path;
}
#endif

/**
 * @brief Loads and compiles the source file backing dotted module @p mod_name.
 *
 * Shared by `(require m)` and `(import (m …))` so the two forms cannot drift
 * apart in what they resolve or how often they load it.  Emits no balancing
 * value of its own: the caller owns the stack contract described on
 * compile_form_require().
 */
static int g_vm_bootstrapping_standard_library = 0;

/* The standalone VM lowers the exact extern declarations used by
 * core.dbsp.sqlite_changefeed, including checkpoint content hashes, through
 * explicit typed native bridges.
 * This is deliberately a closed signature table: it is not a general foreign
 * function interface, and unknown declarations fail compilation rather than
 * becoming ordinary calls to the symbol `extern`. */
typedef struct {
    const char* name;
    const char* result;
    const char* args[12];
    int n_args;
    const char* real_name;
    int native_id;
} VmTypedExternSpec;

static const VmTypedExternSpec VM_TYPED_EXTERNS[] = {
    /* VM-local implementation: this deliberately resets the VM's own logic
     * registry and intern pool rather than depending on the hosted runtime. */
    {"eshkol-logic-reset", "void", {NULL}, 0, "eshkol_logic_registry_reset", 2251},
    /* The capability policy's two entry points. core.capabilities declares
     * these, so without them a program running on this engine could read a
     * policy but never install one — and the engine's own capability gates
     * would have nothing to consult. Installing is one call carrying the whole
     * set, so this table offers no way to add a capability to a policy that is
     * already settled. The runtime's staged installer is deliberately absent.
     * They reach the same process-wide policy store the native runtime uses
     * (lib/core/capability_policy.cpp). */
    {"capability-runtime-clear-raw", "i32", {NULL}, 0, "eshkol_capability_runtime_clear", 2253},
    {"capability-runtime-install-raw", "i32", {"ptr"}, 1, "eshkol_capability_runtime_install", 2254},
    {"sha256-raw", "i32", {"ptr", "i64", "ptr", "i64"}, 4, "eshkol_sha256", VM_NATIVE_SHA256_EXTERN},
    {"hmac-sha256-raw", "i32", {"ptr", "i64", "ptr", "i64", "ptr", "i64"}, 6, "eshkol_hmac_sha256", VM_NATIVE_HMAC_SHA256_EXTERN},
    {"random-bytes-raw", "i32", {"ptr", "i64"}, 2, "eshkol_random_bytes", VM_NATIVE_RANDOM_BYTES_EXTERN},
    {"random-hex-raw", "i32", {"ptr", "i64"}, 2, "eshkol_random_hex", VM_NATIVE_RANDOM_HEX_EXTERN},
    {"sqlite-open-raw", "i64", {"ptr"}, 1, "eshkol_sqlite_open", VM_NATIVE_SQLITE_OPEN},
    {"sqlite-close-raw", "void", {"i64"}, 1, "eshkol_sqlite_close", VM_NATIVE_SQLITE_CLOSE},
    {"sqlite-exec-raw", "i32", {"i64", "ptr"}, 2, "eshkol_sqlite_exec", VM_NATIVE_SQLITE_EXEC},
    {"sqlite-prepare-raw", "i64", {"i64", "ptr"}, 2, "eshkol_sqlite_prepare", VM_NATIVE_SQLITE_PREPARE},
    {"sqlite-step-raw", "i32", {"i64"}, 1, "eshkol_sqlite_step", VM_NATIVE_SQLITE_STEP},
    {"sqlite-reset-raw", "i32", {"i64"}, 1, "eshkol_sqlite_reset", VM_NATIVE_SQLITE_RESET},
    {"sqlite-finalize-raw", "void", {"i64"}, 1, "eshkol_sqlite_finalize", VM_NATIVE_SQLITE_FINALIZE},
    {"sqlite-bind-text-raw", "i32", {"i64", "i32", "ptr"}, 3, "eshkol_sqlite_bind_text", VM_NATIVE_SQLITE_BIND_TEXT},
    {"sqlite-bind-int-raw", "i32", {"i64", "i32", "i64"}, 3, "eshkol_sqlite_bind_int", VM_NATIVE_SQLITE_BIND_INT},
    {"sqlite-bind-double-raw", "i32", {"i64", "i32", "double"}, 3, "eshkol_sqlite_bind_double", VM_NATIVE_SQLITE_BIND_DOUBLE},
    {"sqlite-bind-null-raw", "i32", {"i64", "i32"}, 2, "eshkol_sqlite_bind_null", VM_NATIVE_SQLITE_BIND_NULL},
    {"sqlite-column-text-raw", "i32", {"i64", "i32", "ptr", "i64"}, 4, "eshkol_sqlite_column_text", VM_NATIVE_SQLITE_COLUMN_TEXT},
    {"sqlite-column-bytes-raw", "i64", {"i64", "i32"}, 2, "eshkol_sqlite_column_bytes", VM_NATIVE_SQLITE_COLUMN_BYTES},
    {"sqlite-column-int-raw", "i64", {"i64", "i32"}, 2, "eshkol_sqlite_column_int", VM_NATIVE_SQLITE_COLUMN_INT},
    {"sqlite-column-double-raw", "double", {"i64", "i32"}, 2, "eshkol_sqlite_column_double", VM_NATIVE_SQLITE_COLUMN_DOUBLE},
    {"sqlite-column-count-raw", "i32", {"i64"}, 1, "eshkol_sqlite_column_count", VM_NATIVE_SQLITE_COLUMN_COUNT},
    {"sqlite-column-name-raw", "i32", {"i64", "i32", "ptr", "i64"}, 4, "eshkol_sqlite_column_name", VM_NATIVE_SQLITE_COLUMN_NAME},
    {"sqlite-column-type-raw", "i32", {"i64", "i32"}, 2, "eshkol_sqlite_column_type", VM_NATIVE_SQLITE_COLUMN_TYPE},
    {"sqlite-last-error-raw", "i32", {"i64", "ptr", "i64"}, 3, "eshkol_sqlite_last_error", VM_NATIVE_SQLITE_LAST_ERROR},
    {"sqlite-last-insert-rowid-raw", "i64", {"i64"}, 1, "eshkol_sqlite_last_insert_rowid", VM_NATIVE_SQLITE_LAST_INSERT_ROWID},
    {"sqlite-changes-raw", "i32", {"i64"}, 1, "eshkol_sqlite_changes", VM_NATIVE_SQLITE_CHANGES},
    /* ADR-0018 signed-curvature stereographic chart (lib/core/curvature.esk) */
    {"chart-last-error-raw", "ptr", {NULL}, 0, "eshkol_curvature_last_error", 2350},
    {"chart-convention-id-raw", "i64", {NULL}, 0, "eshkol_curvature_convention_id", 2351},
    {"chart-alpha-raw", "double", {NULL}, 0, "eshkol_curvature_alpha", 2352},
    {"chart-check-header-raw", "i32", {"i64", "double", "double"}, 3, "eshkol_curvature_check_header", 2353},
    {"chart-distance-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_distance", 2354},
    {"chart-sq-distance-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_sq_distance", 2355},
    {"chart-conformal-factor-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_conformal_factor", 2356},
    {"chart-distance-jet-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_distance_jet", 2357},
    {"chart-sq-distance-jet-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_sq_distance_jet", 2358},
    {"chart-sq-distance-grad-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_sq_distance_grad", 2359},
    {"chart-exp-map-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_exp_map", 2360},
    {"chart-log-map-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_log_map", 2361},
    {"chart-transport-raw", "i32", {"ptr", "ptr", "ptr", "double", "ptr"}, 5, "eshkol_curvature_transport", 2362},
    {"chart-mobius-add-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_mobius_add", 2363},
    {"chart-mobius-scalar-raw", "i32", {"double", "ptr", "double", "ptr"}, 4, "eshkol_curvature_mobius_scalar", 2364},
    {"chart-project-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_project", 2365},
    {"chart-riemannian-grad-raw", "i32", {"ptr", "ptr", "double", "ptr"}, 4, "eshkol_curvature_riemannian_grad", 2366},
    {"chart-attention-raw", "i32", {"ptr", "ptr", "ptr", "double", "double", "ptr", "ptr"}, 7, "eshkol_curvature_attention", 2367},
    {"chart-sphere-to-chart-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_sphere_to_chart", 2368},
    {"chart-chart-to-sphere-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_chart_to_sphere", 2369},
    {"chart-migrate-point-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_migrate_point", 2370},
    {"chart-migrate-tangent-raw", "i32", {"ptr", "double", "ptr"}, 3, "eshkol_curvature_migrate_tangent", 2371},
    {"chart-migrate-temperature-raw", "i32", {"double", "double", "ptr"}, 3, "eshkol_curvature_migrate_temperature", 2372},
    /* TensorCore provider typed externs (lib/tensorcore.esk, 3000-3030) */
    {"__tc-adapter-available", "i32", {NULL}, 0, "eshkol_tc_adapter_available", 3000},
    {"__tc-adapter-status", "i32", {NULL}, 0, "eshkol_tc_adapter_status", 3001},
    {"__tc-last-status", "i32", {NULL}, 0, "eshkol_tc_last_status", 3002},
    {"__tc-runtime-capabilities-abi-version", "i32", {NULL}, 0, "eshkol_tc_runtime_capabilities_abi_version", 3003},
    {"__tc-runtime-capabilities-status", "i32", {"ptr", "i32"}, 2, "eshkol_tc_runtime_capabilities_status", 3004},
    {"__tc-known-capability-mask", "i64", {"ptr"}, 1, "eshkol_tc_known_capability_mask", 3005},
    {"__tc-available-capability-mask", "i64", {"ptr"}, 1, "eshkol_tc_available_capability_mask", 3006},
    {"__tc-compiled-backend-mask", "i64", {"ptr"}, 1, "eshkol_tc_compiled_backend_mask", 3007},
    {"__tc-available-backend-mask", "i64", {"ptr"}, 1, "eshkol_tc_available_backend_mask", 3008},
    {"__tc-init", "ptr", {NULL}, 0, "eshkol_tc_init", 3009},
    {"__tc-shutdown", "i32", {"ptr"}, 1, "eshkol_tc_shutdown", 3010},
    {"__tc-device-name", "ptr", {"ptr"}, 1, "eshkol_tc_device_name", 3011},
    {"__tc-device-family", "i32", {"ptr"}, 1, "eshkol_tc_device_family", 3012},
    {"__tc-device-unified-memory", "i32", {"ptr"}, 1, "eshkol_tc_device_unified_memory", 3013},
    {"__tc-device-supports-bf16", "i32", {"ptr"}, 1, "eshkol_tc_device_supports_bf16", 3014},
    {"__tc-device-supports-i8", "i32", {"ptr"}, 1, "eshkol_tc_device_supports_i8", 3015},
    {"__tc-device-supports-tensorops-m5", "i32", {"ptr"}, 1, "eshkol_tc_device_supports_tensorops_m5", 3016},
    {"__tc-buffer-alloc", "ptr", {"ptr", "i64"}, 2, "eshkol_tc_buffer_alloc", 3017},
    {"__tc-buffer-free", "i32", {"ptr", "ptr"}, 2, "eshkol_tc_buffer_free", 3018},
    {"__tc-buffer-map", "ptr", {"ptr"}, 1, "eshkol_tc_buffer_map", 3019},
    {"__tc-buffer-size", "i64", {"ptr"}, 1, "eshkol_tc_buffer_size", 3020},
    {"__tc-dtype-f16", "i32", {NULL}, 0, "eshkol_tc_dtype_f16", 3021},
    {"__tc-dtype-bf16", "i32", {NULL}, 0, "eshkol_tc_dtype_bf16", 3022},
    {"__tc-dtype-f32", "i32", {NULL}, 0, "eshkol_tc_dtype_f32", 3023},
    {"__tc-dtype-i8", "i32", {NULL}, 0, "eshkol_tc_dtype_i8", 3024},
    {"__tc-gemm", "i32", {"ptr", "i32", "ptr", "ptr", "ptr", "i32", "i32", "i32", "double", "double", "i32", "i32"}, 12, "eshkol_tc_gemm", 3025},
    {"__tc-attention-forward", "i32", {"ptr", "ptr", "ptr", "ptr", "ptr", "i32", "i32", "i32", "i32", "i32", "double", "i32"}, 12, "eshkol_tc_attention_forward", 3026},
    {"__tc-last-backend-code", "i32", {NULL}, 0, "eshkol_tc_last_backend_code", 3027},
    {"__tc-last-backend-name", "ptr", {NULL}, 0, "eshkol_tc_last_backend_name", 3028},
    {"__tc-version", "ptr", {NULL}, 0, "eshkol_tc_version", 3029},
    {"__tc-status-string", "ptr", {"i32"}, 1, "eshkol_tc_status_string", 3030},
    /* Moonlab Quantum / VQE / qexpect provider typed externs (lib/agent/quantum.esk, 3040-3075) */
    {"quantum-state-create-raw", "i64", {"i32"}, 1, "eshkol_quantum_state_create", 3040},
    {"quantum-state-destroy-raw", "void", {"i64"}, 1, "eshkol_quantum_state_destroy", 3041},
    {"quantum-num-qubits-raw", "i32", {"i64"}, 1, "eshkol_quantum_num_qubits", 3042},
    {"quantum-gate-hadamard-raw", "i32", {"i64", "i32"}, 2, "eshkol_quantum_gate_hadamard", 3043},
    {"quantum-gate-pauli-x-raw", "i32", {"i64", "i32"}, 2, "eshkol_quantum_gate_pauli_x", 3044},
    {"quantum-gate-pauli-y-raw", "i32", {"i64", "i32"}, 2, "eshkol_quantum_gate_pauli_y", 3045},
    {"quantum-gate-pauli-z-raw", "i32", {"i64", "i32"}, 2, "eshkol_quantum_gate_pauli_z", 3046},
    {"quantum-gate-cnot-raw", "i32", {"i64", "i32", "i32"}, 3, "eshkol_quantum_gate_cnot", 3047},
    {"quantum-gate-rx-raw", "i32", {"i64", "i32", "double"}, 3, "eshkol_quantum_gate_rx", 3048},
    {"quantum-gate-ry-raw", "i32", {"i64", "i32", "double"}, 3, "eshkol_quantum_gate_ry", 3049},
    {"quantum-gate-rz-raw", "i32", {"i64", "i32", "double"}, 3, "eshkol_quantum_gate_rz", 3050},
    {"quantum-measure-raw", "i32", {"i64", "i32"}, 2, "eshkol_quantum_measure", 3051},
    {"quantum-expectation-z-raw", "double", {"i64", "i32"}, 2, "eshkol_quantum_expectation_z", 3052},
    {"quantum-last-error-raw", "i32", {"ptr", "i64"}, 2, "eshkol_quantum_last_error", 3053},
    {"bell-chsh-raw", "double", {"i32"}, 1, "eshkol_quantum_bell_chsh", 3054},
    {"vqe-make-h2-hamiltonian-raw", "i64", {"double"}, 1, "eshkol_vqe_make_h2_hamiltonian", 3055},
    {"vqe-make-lih-hamiltonian-raw", "i64", {"double"}, 1, "eshkol_vqe_make_lih_hamiltonian", 3056},
    {"vqe-make-h2o-hamiltonian-raw", "i64", {NULL}, 0, "eshkol_vqe_make_h2o_hamiltonian", 3057},
    {"vqe-pauli-create-raw", "i64", {"i32", "i32", "double", "i32"}, 4, "eshkol_vqe_pauli_create", 3058},
    {"vqe-pauli-add-term-raw", "i32", {"i64", "i32", "double", "ptr"}, 4, "eshkol_vqe_pauli_add_term", 3059},
    {"vqe-qgt-compute-raw", "i64", {"i64", "double", "double", "double", "double"}, 5, "eshkol_vqe_qgt_compute", 3060},
    {"vqe-qgt-get-raw", "double", {"i64", "i64"}, 2, "eshkol_vqe_qgt_get", 3061},
    {"hamiltonian-destroy-raw", "void", {"i64"}, 1, "eshkol_vqe_hamiltonian_destroy", 3062},
    {"hamiltonian-exact-energy-raw", "double", {"i64"}, 1, "eshkol_vqe_hamiltonian_exact_ground_energy", 3063},
    {"vqe-optimize-raw", "double", {"i64", "i32"}, 2, "eshkol_vqe_optimize", 3064},
    {"vqe-gradient-context-create-raw", "i64", {"i64"}, 1, "eshkol_vqe_gradient_context_create", 3065},
    {"vqe-gradient-context-destroy-raw", "void", {"i64"}, 1, "eshkol_vqe_gradient_context_destroy", 3066},
    {"vqe-gradient-parameter-count-raw", "i64", {"i64"}, 1, "eshkol_vqe_gradient_parameter_count", 3067},
    {"vqe-gradient-set-parameter-raw", "i32", {"i64", "i32", "double"}, 3, "eshkol_vqe_gradient_set_parameter", 3068},
    {"vqe-gradient-compute-raw", "i32", {"i64"}, 1, "eshkol_vqe_gradient_compute", 3069},
    {"vqe-gradient-get-raw", "double", {"i64", "i32"}, 2, "eshkol_vqe_gradient_get", 3070},
    {"qexpect-create-raw", "i64", {"i32"}, 1, "eshkol_qexpect_create", 3071},
    {"qexpect-destroy-raw", "void", {"i64"}, 1, "eshkol_qexpect_destroy", 3072},
    {"qexpect-add-gate-raw", "i32", {"i64", "i32", "i32", "i32", "i32", "double"}, 6, "eshkol_qexpect_add_gate", 3073},
    {"qexpect-add-term-raw", "i32", {"i64", "double", "ptr"}, 3, "eshkol_qexpect_add_term", 3074},
    {"qexpect-parameter-count-raw", "i64", {"i64"}, 1, "eshkol_qexpect_parameter_count", 3075},
    /* Moonlab PQC ML-KEM provider typed externs (lib/agent/pqc.esk, 3080-3083) */
    {"mlkem-keygen-raw", "i32", {"i32", "ptr", "ptr"}, 3, "eshkol_mlkem_keygen", 3080},
    {"mlkem-encaps-raw", "i32", {"i32", "ptr", "ptr", "ptr"}, 4, "eshkol_mlkem_encaps", 3081},
    {"mlkem-decaps-raw", "i32", {"i32", "ptr", "ptr", "ptr"}, 4, "eshkol_mlkem_decaps", 3082},
    {"mlkem-last-error-raw", "i32", {"ptr", "i64"}, 2, "eshkol_mlkem_last_error", 3083},
};

static const VmTypedExternSpec* vm_typed_extern_spec(const Node* form) {
    if (!form || form->type != N_LIST || form->n_children < 3 ||
        !is_sym(form->children[0], "extern") ||
        form->children[1]->type != N_SYMBOL || form->children[2]->type != N_SYMBOL)
        return NULL;
    const char* name = form->children[2]->symbol;
    for (size_t i = 0; i < sizeof(VM_TYPED_EXTERNS) / sizeof(VM_TYPED_EXTERNS[0]); ++i) {
        const VmTypedExternSpec* spec = &VM_TYPED_EXTERNS[i];
        if (strcmp(name, spec->name) != 0) continue;
        if (strcmp(form->children[1]->symbol, spec->result) != 0 ||
            form->n_children != spec->n_args + 5) return NULL;
        for (int a = 0; a < spec->n_args; ++a) {
            Node* arg = form->children[3 + a];
            if (arg->type != N_SYMBOL || strcmp(arg->symbol, spec->args[a]) != 0)
                return NULL;
        }
        Node* modifier = form->children[3 + spec->n_args];
        Node* real_name = form->children[4 + spec->n_args];
        if (modifier->type != N_SYMBOL || strcmp(modifier->symbol, ":real") != 0 ||
            real_name->type != N_SYMBOL || strcmp(real_name->symbol, spec->real_name) != 0)
            return NULL;
        return spec;
    }
    return NULL;
}

/* Native sockets own kernel descriptors through the hosted resource lease
 * registry, which the bytecode VM does not carry; report that explicitly. */
static int vm_extern_is_socket_lease(const Node* form) {
    if (!form || form->type != N_LIST || form->n_children < 2) return 0;
    Node* real_name = form->children[form->n_children - 1];
    return real_name && real_name->type == N_SYMBOL &&
           (strncmp(real_name->symbol, "eshkol_net_", 11) == 0 ||
            strncmp(real_name->symbol, "eshkol_tls_", 11) == 0);
}

static int vm_extern_is_thread_primitive(const Node* form) {
    if (!form || form->type != N_LIST || form->n_children < 5) return 0;
    Node* real_name = form->children[form->n_children - 1];
    return real_name && real_name->type == N_SYMBOL &&
           (strncmp(real_name->symbol, "eshkol_mutex_", 13) == 0 ||
            strncmp(real_name->symbol, "eshkol_condvar_", 15) == 0);
}

static int vm_compile_typed_extern_binding(FuncChunk* c, Node* form) {
    const VmTypedExternSpec* spec = vm_typed_extern_spec(form);
    if (!spec && vm_extern_is_thread_primitive(form)) {
        const char* tname = form->children[2]->symbol;
        const char* rname = form->children[form->n_children - 1]->symbol;
        int n_args = form->n_children - 5;
        if (n_args < 0) n_args = 0;
        if (resolve_local(c, tname) < 0) {
            if (add_local(c, tname) < 0) {
                vm_compile_error("unable to allocate thread extern binding", tname);
                return 0;
            }
            int function_constant = chunk_add_const(c, INT_VAL(0));
            if (function_constant < 0) {
                vm_compile_error("unable to allocate thread extern closure constant", tname);
                return 0;
            }
            int64_t ret_val = (strstr(rname, "_create") != NULL) ? 1 :
                              (strstr(rname, "_timeout_code") != NULL) ? 60 : 0;
            int ret_const = chunk_add_const(c, INT_VAL(ret_val));
            int skip_body = placeholder(c);
            int function_pc = c->code_len;
            c->constants[function_constant].as.i = VM_PACK_FUNC_ARITY(function_pc, n_args);
            chunk_emit(c, OP_CONST, ret_const);
            chunk_emit(c, OP_RETURN, 0);
            patch(c, skip_body, OP_JUMP, c->code_len);
            chunk_emit(c, OP_CLOSURE, function_constant);
        }
        return 1;
    }
    if (!spec && vm_extern_is_socket_lease(form)) {
        vm_compile_error("core.net and core.tls are not supported by the bytecode VM",
                         "TCP/UDP/TLS sockets run on the native JIT and AOT engines");
        return 0;
    }
    if (!spec) {
        vm_compile_error("unsupported or malformed VM extern declaration",
                         "only the exact core.capabilities, agent.sqlite and agent.crypto ABI signatures are admitted");
        return 0;
    }
    if (resolve_local(c, spec->name) >= 0) {
        vm_compile_error("duplicate typed extern declaration", spec->name);
        return 0;
    }

    /* Materialize a normal bytecode closure so ESKB carries only the stable
     * native-call ID; no process pointer or foreign symbol is serialized. */
    if (add_local(c, spec->name) < 0) {
        vm_compile_error("unable to allocate typed extern binding", spec->name);
        return 0;
    }
    int function_constant = chunk_add_const(c, INT_VAL(0));
    if (function_constant < 0) {
        vm_compile_error("unable to allocate typed extern closure constant", spec->name);
        return 0;
    }
    int skip_body = placeholder(c);
    int function_pc = c->code_len;
    c->constants[function_constant].as.i = VM_PACK_FUNC_ARITY(function_pc, spec->n_args);
    for (int a = 0; a < spec->n_args; ++a) chunk_emit(c, OP_GET_LOCAL, a);
    chunk_emit(c, OP_NATIVE_CALL, spec->native_id);
    chunk_emit(c, OP_RETURN, 0);
    patch(c, skip_body, OP_JUMP, c->code_len);
    chunk_emit(c, OP_CLOSURE, function_constant);
    return 1;
}

#include "vm_binding_origins.h"

static uint64_t vm_binding_source_hash(const char* source) {
    uint64_t hash = UINT64_C(14695981039346656037);
    for (const unsigned char* p = (const unsigned char*)source; *p; ++p)
        hash = (hash ^ *p) * UINT64_C(1099511628211);
    return hash;
}

static uint32_t vm_module_binding_id(const char* module, const char* name,
                                      int line, uint64_t source_hash) {
    if (!module || !name) return 0;
    for (size_t i = 0; i < sizeof(vm_binding_origins)/sizeof(vm_binding_origins[0]); ++i) {
        const VmBindingOrigin* origin = &vm_binding_origins[i];
        if (origin->line == line && origin->source_hash == source_hash &&
            strcmp(origin->module, module) == 0 && strcmp(origin->name, name) == 0)
            return origin->id;
    }
    return 0;
}

static uint32_t vm_local_binding_id(const FuncChunk* c, int slot) {
    for (int i = c->n_locals - 1; i >= 0; --i)
        if (c->locals[i].slot == slot) return c->locals[i].coverage_binding_id;
    return 0;
}

static void vm_emit_binding_read(FuncChunk* c, uint32_t id) {
    if (id && vm_language_coverage_compilation_enabled())
        chunk_emit(c, OP_LANGUAGE_COVERAGE_READ, (int)id);
}

static int vm_reject_linear_violations(const char* source, const char* source_name);

static int vm_compile_module_by_name(FuncChunk* c, const char* mod_name,
                                     int enforce_visibility, const char** exports, int max_exports) {
    if (!mod_name || !*mod_name) return -1;
#ifndef ESHKOL_VM_WASM
    if (vm_embed_active && vm_embed_active->executing && !eshkol_stdlib_module_path(mod_name)) {
        vm_compile_error("module is unavailable in the embedded VM", mod_name);
        return -1;
    }
#endif

    if (!eshkol_module_name_allowed(mod_name)) {
        compile_packed_string_literal(c, ESHKOL_MODULE_REFUSAL_PREFIX,
                                      sizeof(ESHKOL_MODULE_REFUSAL_PREFIX) - 1);
        compile_packed_string_literal(c, mod_name, strlen(mod_name));
        chunk_emit(c, OP_NATIVE_CALL, 554); /* _string-append-2 */
        chunk_emit(c, OP_NATIVE_CALL, 237); /* error */
        return -1;
    }

#if defined(ESHKOL_VM_TEST_MODULES) || defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES)
    /* The differential WASM build has already loaded the canonical stdlib
     * image. Test fixtures may require it just as desktop programs do, but it
     * must not be reopened through MEMFS. */
    const char* installed_path = eshkol_stdlib_module_path(mod_name);
    if (installed_path && strcmp(installed_path, "stdlib.esk") == 0) return 0;
#endif

#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES) && !defined(ESHKOL_VM_TEST_MODULES)
    char path[VM_MAX_MODULE_PATH];
    const char* embedded_source = NULL;
    char* provided_source = NULL;
    if (installed_path) {
#ifndef ESHKOL_VM_EXTERNAL_MODULE_PACK
        if (!vm_embedded_module_lookup(installed_path, &embedded_source, path, sizeof(path)))
#endif
        {
            const int length = snprintf(path, sizeof(path), "/__eshkol_external__/%s", installed_path);
            if (length < 0 || (size_t)length >= sizeof(path)) {
                vm_compile_error("installed module path is too long", mod_name);
                return -1;
            }
            provided_source = vm_external_module_source(installed_path);
            if (!provided_source) {
                vm_compile_error("installed browser module is unavailable", mod_name);
                return -1;
            }
        }
    } else {
        provided_source = vm_guest_module_source(mod_name, g_compiler_ctx.source_path, path, sizeof(path));
        if (!provided_source) {
            char message[512];
            snprintf(message, sizeof(message), "module source not found: %s", mod_name);
            vm_compile_error(message, "load/require must resolve an existing source file");
            return -1;
        }
    }
#else
    /* Both dotted module names and path literals go through the same resolver
     * as native JIT/AOT. Its source_path argument makes nested relative loads
     * resolve beside the file currently being compiled. */
    char path[VM_MAX_MODULE_PATH];
    char base_dir[VM_MAX_MODULE_PATH];
    vm_source_base_dir(g_compiler_ctx.source_path, base_dir, sizeof(base_dir));
    if (!eshkol_resolve_module_source_path_c(
            mod_name, base_dir, NULL, path, sizeof(path))) {
        char msg[512];
        snprintf(msg, sizeof(msg), "module source not found: %s", mod_name);
        vm_compile_error(msg,
                         "load/require must resolve an existing source file");
        return -1;
    }
#endif

    /* Track the canonical path, not the spelling, so `x.esk` and `./x.esk`
     * cannot compile the same module twice. */
    const int tracked = vm_track_loaded_module(path);
    if (tracked < 0 || (tracked == 0 && (!exports || max_exports <= 0))) {
#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES) && !defined(ESHKOL_VM_TEST_MODULES)
        free(provided_source);
#endif
        return tracked;
    }

#if defined(ESHKOL_VM_PRODUCT_EMBEDDED_MODULES) && !defined(ESHKOL_VM_TEST_MODULES)
    char* src = provided_source ? provided_source : strdup(embedded_source);
    if (!src) {
        vm_compile_error("cannot allocate browser module source buffer", path);
        return -1;
    }
    size_t len = strlen(src);
#else
    FILE* mf = fopen(path, "r");
    if (!mf) {
        char msg[512];
        snprintf(msg, sizeof(msg), "cannot open module source: %s", path);
        vm_compile_error(msg, "the resolved load target is not readable");
        return -1;
    }
    if (fseek(mf, 0, SEEK_END) != 0) {
        fclose(mf);
        vm_compile_error("cannot seek module source", path);
        return -1;
    }
    long len = ftell(mf);
    if (len < 0 || fseek(mf, 0, SEEK_SET) != 0) {
        fclose(mf);
        vm_compile_error("cannot measure module source", path);
        return -1;
    }
    char* src = (char*)malloc((size_t)len + 1);
    if (!src) {
        fclose(mf);
        vm_compile_error("cannot allocate module source buffer", path);
        return -1;
    }
    size_t got = fread(src, 1, (size_t)len, mf);
    fclose(mf);
    if (got != (size_t)len) {
        free(src);
        vm_compile_error("cannot read complete module source", path);
        return -1;
    }
    src[len] = '\0';
#endif

    /* The bootstrap establishes the compiler's standard environment. A source
     * dependency selected by the program receives the same type and ownership
     * judgment as its entry unit before its forms can contribute bytecode. */
    if (tracked > 0 && !g_vm_bootstrapping_standard_library &&
        vm_reject_type_violations(src, path)) {
        free(src);
        return -1;
    }

    /* Parse the complete module before compiling it. This gives loaded source
     * the same forward-procedure and same-location redefinition semantics as
     * the entry unit, including forms separated by effects. */
    const char* saved_src = src_ptr;
    const char* saved_source_path = g_compiler_ctx.source_path;
    char* owned_source_path = strdup(path);
    if (!owned_source_path) {
        free(src);
        vm_compile_error("cannot retain module source path", path);
        return -1;
    }
    Node* forms[VM_MAX_FORWARD_FUNCTIONS * 8];
    uint32_t binding_ids[VM_MAX_FORWARD_FUNCTIONS * 8] = {0};
    const uint64_t source_hash = vm_binding_source_hash(src);
    const char* line_cursor = src;
    int source_line = 1;
    int n_forms = 0;
    src_ptr = src;
    while (n_forms < (int)(sizeof(forms) / sizeof(forms[0]))) {
        skip_ws();
        if (!*src_ptr) break;
        while (line_cursor < src_ptr) if (*line_cursor++ == '\n') ++source_line;
        const int definition_line = source_line;
        Node* expr = parse_sexp();
        if (!expr) break;
        binding_ids[n_forms] = vm_module_binding_id(mod_name,
            vm_define_bound_name(expr), definition_line, source_hash);
        forms[n_forms++] = expr;
    }

    skip_ws();
    if (*src_ptr && n_forms == (int)(sizeof(forms) / sizeof(forms[0]))) {
        vm_compile_error("module contains too many forms", path);
        for (int i = 0; i < n_forms; ++i) free_node(forms[i]);
        src_ptr = saved_src;
        g_compiler_ctx.source_path = saved_source_path;
        free(owned_source_path);
        free(src);
        return -1;
    }
    const int discovered_exports = exports && max_exports > 0
        ? vm_collect_module_form_exports(forms, n_forms, exports, max_exports) : 0;
    if (tracked == 0) {
        for (int i = 0; i < n_forms; ++i) free_node(forms[i]);
        src_ptr = saved_src;
        g_compiler_ctx.source_path = saved_source_path;
        free(owned_source_path);
        free(src);
        return discovered_exports;
    }

    if (g_vm_bootstrapping_standard_library) {
        int kept = 0;
        for (int i = 0; i < n_forms; ++i) {
            Node* form = forms[i];
            const char* name = vm_define_bound_name(form);
            /* An extern this engine has no binding for is dropped rather than
             * failing the bootstrap — core.net and core.tls declare sockets the
             * bytecode VM does not carry, and the modules around them still
             * load. One the typed table admits is kept and compiled below, so a
             * module in the standard library reaches the runtime entry points it
             * declares: that is what lets core.capabilities install a policy
             * here as well as on the native engines. */
            int droppable_extern = form->type == N_LIST && form->n_children > 0 &&
                                   is_sym(form->children[0], "extern") &&
                                   vm_typed_extern_spec(form) == NULL;
            if (droppable_extern || (name && resolve_local(c, name) >= 0)) {
                free_node(form);
            } else {
                binding_ids[kept] = binding_ids[i];
                forms[kept++] = form;
            }
        }
        n_forms = kept;
    }
    const char* exported[128];
    int n_exported = 0;
    int has_provide = 0;
    /* Public exports remain bounded by the existing ABI, but private names
     * must cover every definition in the loaded module. A fixed 128/256
     * table silently truncated core.sblc (152 definitions), leaving tail
     * helpers unmangled and unresolved. Size the temporary tables from the
     * forms actually parsed. */
    const size_t binding_capacity = n_forms ? (size_t)n_forms : 1;
    const char** defined = calloc(binding_capacity, sizeof(*defined));
    const char** private_names = calloc(binding_capacity, sizeof(*private_names));
    if (!defined || !private_names) {
        free(defined);
        free(private_names);
        vm_compile_error("cannot allocate module binding tables", mod_name);
        for (int i = 0; i < n_forms; ++i) free_node(forms[i]);
        src_ptr = saved_src;
        g_compiler_ctx.source_path = saved_source_path;
        free(owned_source_path);
        free(src);
        return -1;
    }
    int n_defined = 0;
    for (int i = 0; i < n_forms; ++i) {
        Node* form = forms[i];
        if (!form || form->type != N_LIST || form->n_children < 1) continue;
        if (is_sym(form->children[0], "provide")) {
            has_provide = 1;
            for (int e = 1; e < form->n_children && n_exported < 128; ++e)
                if (form->children[e]->type == N_SYMBOL) {
                    exported[n_exported] = vm_name_keep(form->children[e]->symbol);
                    n_exported++;
                }
        } else if (is_sym(form->children[0], "define") && form->n_children >= 2) {
            Node* name = form->children[1];
            const char* symbol = name->type == N_SYMBOL ? name->symbol :
                (name->type == N_LIST && name->n_children > 0 &&
                 name->children[0]->type == N_SYMBOL ? name->children[0]->symbol : NULL);
            if (symbol && (size_t)n_defined < binding_capacity) {
                defined[n_defined] = vm_name_keep(symbol);
                n_defined++;
            }
        }
    }
    int n_private = 0;
    if (enforce_visibility && has_provide) {
        for (int i = 0; i < n_exported; ++i)
            vm_register_public_import(exported[i]);
        for (int i = 0; i < n_defined && (size_t)n_private < binding_capacity; ++i) {
            if (!vm_private_name_contains(exported, n_exported, defined[i])) {
                private_names[n_private] = vm_name_keep(defined[i]);
                n_private++;
                vm_register_private_import(vm_mangled_private_name(defined[i], mod_name));
            }
        }
        for (int i = 0; i < n_forms; ++i)
            vm_mangle_module_form(forms[i], mod_name, private_names, n_private);
    }


    /* The module gets its own redefined-name table; the importer's is
     * restored once the module's forms are compiled. */
    const char** saved_redefined = g_vm_redefined_names;
    const int saved_n_redefined = g_vm_n_redefined;
    const int saved_redefined_capacity = g_vm_redefined_capacity;
    g_vm_redefined_names = NULL;
    g_vm_n_redefined = 0;
    g_vm_redefined_capacity = 0;
    vm_register_redefined_from_forms(forms, n_forms);
    vm_preregister_unit_syntax(c, forms, n_forms);
    {
        int before_reserve = c->n_locals;
        vm_reserve_function_slots(c, forms, n_forms);
        vm_commit_toplevel_bindings(c, before_reserve);
    }

    const char* boxed_names[256];
    int n_boxed = 0;
    for (int i = 0; i < n_forms && n_boxed < 256; ++i) {
        Node* form = forms[i];
        if (!form || form->type != N_LIST || form->n_children < 3 ||
            form->children[0]->type != N_SYMBOL ||
            !eshkol_syntax_base_is(form->children[0]->symbol, "define") ||
            form->children[1]->type != N_SYMBOL)
            continue;
        const char* name = form->children[1]->symbol;
        int has_set = 0;
        for (int j = 0; j < n_forms; ++j) {
            if (scan_for_set(forms[j], name)) has_set = 1;
        }
        /* A guard clause is an implicit closure even when no source lambda
         * captures this binding. Conservatively box every mutated module
         * value so loaded modules share the entry unit's semantics. */
        if (has_set) {
            boxed_names[n_boxed] = vm_name_keep(name);
            n_boxed++;
        }
    }

    g_compiler_ctx.source_path = owned_source_path;
    g_vm_module_predeclared_depth++;
    for (int i = 0; i < n_forms; ++i) {
        int before = c->n_locals;
        int do_box = 0;
        if (forms[i]->type == N_LIST && forms[i]->n_children >= 3 &&
            forms[i]->children[0]->type == N_SYMBOL &&
            eshkol_syntax_base_is(forms[i]->children[0]->symbol, "define") &&
            forms[i]->children[1]->type == N_SYMBOL) {
            for (int b = 0; b < n_boxed; ++b) {
                if (strcmp(boxed_names[b], forms[i]->children[1]->symbol) == 0) {
                    do_box = 1;
                    break;
                }
            }
        }
        if (forms[i]->type == N_LIST && forms[i]->n_children > 0 &&
            is_sym(forms[i]->children[0], "extern")) {
            (void)vm_compile_typed_extern_binding(c, forms[i]);
        } else if (do_box) vm_compile_boxed_variable_define(c, forms[i]);
        else compile_expr(c, forms[i], 0);
        const char* bound = vm_define_bound_name(forms[i]);
        if (bound) {
            int slot = resolve_local(c, bound);
            if (slot >= 0) c->locals[slot].coverage_binding_id = binding_ids[i];
        }
        if (c->n_locals == before) chunk_emit(c, OP_POP, 0);
        vm_commit_toplevel_bindings(c, before);
        free_node(forms[i]);
    }

    g_vm_module_predeclared_depth--;

    free((void*)g_vm_redefined_names);
    g_vm_redefined_names = saved_redefined;
    g_vm_n_redefined = saved_n_redefined;
    g_vm_redefined_capacity = saved_redefined_capacity;
    src_ptr = saved_src;
    g_compiler_ctx.source_path = saved_source_path;
    free(owned_source_path);
    free(src);
    free(defined);
    free(private_names);
    return discovered_exports;
}

/* Establish the same canonical stdlib namespace that native compilation
 * exposes. Under product WASM this is supplied by the generated bootstrap
 * cache; the source loader is used by desktop VM builds and by that cache's
 * generator. */
static void vm_compile_standard_library(FuncChunk* c) {
#if !defined(ESHKOL_VM_NO_DISASM) || defined(ESHKOL_VM_BUILDING_STDLIB_CACHE)
    g_vm_bootstrapping_standard_library = 1;
    vm_compile_module_by_name(c, "stdlib", 1, NULL, 0);
    g_vm_bootstrapping_standard_library = 0;
#else
    (void)c;
#endif
}

/* Module discovery belongs to one compilation unit. The compiler context is
 * reused by source, ESKB, and REPL entry points, so stale discovery here would
 * omit modules from a later program. */
static void vm_reset_compilation_unit_modules(void) {
    /* Forward slots and the user-binding boundary belong to the old root
     * chunk. A fresh prelude must reserve and populate its own slots, even
     * after another instance has loaded the same modules in this process. */
    vm_clear_forward_function_slots();
    vm_clear_redefined_toplevel_names();
    vm_clear_import_bindings();
    vm_set_user_locals_base(0);
    g_compiler_ctx.n_loaded = 0;
    g_compiler_ctx.n_unit_libraries = 0;
    g_vm_n_private_imports = 0;
    g_vm_n_public_imports = 0;
    vm_clear_planned_libraries();
}

/* A persistent REPL evaluation may load modules while it compiles. If that
 * evaluation later fails, its bytecode and locals are rolled back, so restore
 * the compiler-side module and forward-function registries too. Loading a
 * module appends entries to these per-unit registries; restoring their counts
 * makes the next eval compile those sources and reserve their function slots
 * again. */
typedef struct VmModuleStateSnapshot {
    int n_forward_functions;
    int n_loaded;
    int n_unit_libraries;
    int n_private_imports;
    int n_public_imports;
    int n_import_bindings;
    int n_planned_libraries;
} VmModuleStateSnapshot;

static void vm_module_state_snapshot(VmModuleStateSnapshot* snapshot) {
    if (!snapshot) return;
    snapshot->n_forward_functions = g_vm_n_forward_functions;
    snapshot->n_loaded = g_compiler_ctx.n_loaded;
    snapshot->n_unit_libraries = g_compiler_ctx.n_unit_libraries;
    snapshot->n_private_imports = g_vm_n_private_imports;
    snapshot->n_public_imports = g_vm_n_public_imports;
    snapshot->n_import_bindings = g_vm_n_import_bindings;
    snapshot->n_planned_libraries = g_vm_n_planned_libraries;
}

/* A restore only ever truncates: entries past a registry's count are not
 * referenced (vm_names_reclaim may have freed their names), so a count is
 * never raised back over them. */
#define VM_RESTORE_COUNT(count, saved) do { if ((saved) < (count)) (count) = (saved); } while (0)
static void vm_module_state_restore(const VmModuleStateSnapshot* snapshot) {
    if (!snapshot) return;
    VM_RESTORE_COUNT(g_vm_n_forward_functions, snapshot->n_forward_functions);
    VM_RESTORE_COUNT(g_compiler_ctx.n_loaded, snapshot->n_loaded);
    VM_RESTORE_COUNT(g_compiler_ctx.n_unit_libraries, snapshot->n_unit_libraries);
    VM_RESTORE_COUNT(g_vm_n_private_imports, snapshot->n_private_imports);
    VM_RESTORE_COUNT(g_vm_n_public_imports, snapshot->n_public_imports);
    VM_RESTORE_COUNT(g_vm_n_import_bindings, snapshot->n_import_bindings);
    VM_RESTORE_COUNT(g_vm_n_planned_libraries, snapshot->n_planned_libraries);
}
#undef VM_RESTORE_COUNT

/**
 * @brief Compile a `(require module.name)` form: resolves the dotted
 *        module name to a `lib/module/name.esk` source path, and if not
 *        already loaded (tracked in the compiler context to avoid
 *        double-loading), reads and compiles that file's top-level forms
 *        inline. Product WASM resolves only the embedded bootstrap; the
 *        source loader is intentionally unavailable there.
 */
static void compile_form_require(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    const int inline_load = is_sym(head, "load");
    (void)tail;
    /* A `(require …)` form is an expression and MUST leave exactly one value on
     * the stack when it adds no top-level binding: the top-level (and function
     * body) compilers emit an OP_POP after any expression that grew no local,
     * so a require that emits nothing would have that POP discard a *live*
     * value — silently shifting every subsequent binding down one slot (the
     * classic "define after (require stdlib) is unbound" corruption).  The
     * no-op fast paths below therefore push an explicit OP_NIL placeholder that
     * the caller's POP balances; the file-loading path adds real bindings, so a
     * placeholder is emitted there only if it happened to add none. */
    int locals_at_start = c->n_locals;
    for (int i = 1; i < node->n_children; ++i) {
        const Node* module_node = node->children[i];
        if (module_node->type != N_SYMBOL && module_node->type != N_STRING) continue;
        const char* module_name = module_node->type == N_STRING
            ? module_node->string_data : module_node->symbol;
        /* A `require` may also name a library this unit defines: the two
         * module styles share one namespace, so `(require m)` after
         * `(define-library (m) …)` must not go to disk either. */
        if (module_name && !vm_unit_library_defined(module_name)) {
            vm_compile_module_by_name(c, module_name, !inline_load, NULL, 0);
        }
    }
    /* Balance the caller's POP when the require added no binding of its own
     * (empty/absent module, or a malformed require). */
    if (c->n_locals == locals_at_start) chunk_emit(c, OP_NIL, 0);
    return;
}

/** @brief Compile `(load "path.esk")` through the same source resolver used
 *         by require/import. Loaded definitions become bindings in the
 *         current top-level environment; a file with no binding emits NIL so
 *         the caller's normal expression-pop bookkeeping remains balanced. */
static void compile_form_load(FuncChunk* c, Node* node, int tail) {
    (void)tail;
    int locals_at_start = c->n_locals;
    if (node->n_children == 2 && node->children[1]->type == N_STRING)
        vm_compile_module_by_name(c, node->children[1]->string_data, 0, NULL, 0);
    if (c->n_locals == locals_at_start) chunk_emit(c, OP_NIL, 0);
}

/**
 * @brief Resolves one R7RS import set of a SAME-UNIT library, emitting the
 *        aliases it asks for and reporting the names it makes visible.
 *
 * The VM has one global top level and therefore no visibility boundary, so
 * `only` and `except` need no code — they only narrow which names a `prefix`
 * further out is applied to.  `rename` and `prefix` DO need code: they are
 * the import sets that introduce new names, which the native front end also
 * lowers to plain `define` aliases.
 *
 * @return the number of names @p visible received, or -1 when the set does
 *   not bottom out in a library this compilation unit defines (in which case
 *   nothing was emitted and the caller falls back to the module search path).
 */
static int vm_resolve_unit_import_set(const Node* set,
                                      const char** visible, int max_visible) {
    if (!set || set->type != N_LIST || set->n_children < 1) return -1;
    const Node* head = set->children[0];

    if (head->type == N_SYMBOL && set->n_children >= 2 &&
        (eshkol_syntax_base_is(head->symbol, "only") || eshkol_syntax_base_is(head->symbol, "except") ||
         eshkol_syntax_base_is(head->symbol, "prefix") || eshkol_syntax_base_is(head->symbol, "rename"))) {
        int n = vm_resolve_unit_import_set(set->children[1], visible, max_visible);
        if (n < 0) return -1;

        if (eshkol_syntax_base_is(head->symbol, "only")) {
            int kept = 0;
            for (int i = 0; i < n; i++) {
                for (int a = 2; a < set->n_children; a++) {
                    if (set->children[a]->type == N_SYMBOL &&
                        strcmp(set->children[a]->symbol, visible[i]) == 0) {
                        if (kept != i) visible[kept] = vm_name_keep(visible[i]);
                        kept++;
                        break;
                    }
                }
            }
            return kept;
        }
        if (eshkol_syntax_base_is(head->symbol, "except")) {
            int kept = 0;
            for (int i = 0; i < n; i++) {
                int excluded = 0;
                for (int a = 2; a < set->n_children; a++) {
                    if (set->children[a]->type == N_SYMBOL &&
                        strcmp(set->children[a]->symbol, visible[i]) == 0) { excluded = 1; break; }
                }
                if (excluded) continue;
                if (kept != i) visible[kept] = vm_name_keep(visible[i]);
                kept++;
            }
            return kept;
        }
        if (eshkol_syntax_base_is(head->symbol, "rename")) {
            for (int a = 2; a < set->n_children; a++) {
                const Node* pair = set->children[a];
                if (pair->type != N_LIST || pair->n_children != 2) continue;
                if (pair->children[0]->type != N_SYMBOL ||
                    pair->children[1]->type != N_SYMBOL) continue;
                const char* from = pair->children[0]->symbol;
                const char* to = pair->children[1]->symbol;
                for (int i = 0; i < n; i++) {
                    if (strcmp(visible[i], from) != 0) continue;
                    vm_register_import_binding(to, from);
                    visible[i] = vm_name_keep(to);
                    break;
                }
            }
            return n;
        }
        /* prefix: the last element is the prefix symbol */
        const Node* prefix = set->children[set->n_children - 1];
        if (prefix->type != N_SYMBOL) return n;
        for (int i = 0; i < n; i++) {
            const char* alias = vm_name_keepf("%s%s", prefix->symbol, visible[i]);
            vm_register_import_binding(alias, visible[i]);
            visible[i] = vm_name_keep(alias);
        }
        return n;
    }

    /* Base case: a library name datum. */
    char name[256];
    if (!vm_library_name_from_datum(set, name, sizeof(name))) return -1;
    int idx = vm_unit_library_index(name);
    if (idx < 0) return -1;
    int n = g_compiler_ctx.unit_libraries[idx].n_exports;
    if (n > max_visible) n = max_visible;
    for (int i = 0; i < n; i++) {
        visible[i] = vm_name_keep(g_compiler_ctx.unit_libraries[idx].exports[i]);
    }
    return n;
}

/* Apply the same import-set algebra to a file-backed module surface. The
 * names are provider spellings; only aliases are recorded in the VM lookup
 * table, so no generated value-copying definitions can mask identity. */
static int vm_register_external_import_set(const Node* set,
                                           const char** visible, int max_visible) {
    if (!set || set->type != N_LIST || set->n_children < 1) return -1;
    const Node* head = set->children[0];
    if (head->type != N_SYMBOL || set->n_children < 2) return max_visible;
    if (eshkol_syntax_base_is(head->symbol, "only") || eshkol_syntax_base_is(head->symbol, "except") ||
        eshkol_syntax_base_is(head->symbol, "prefix") || eshkol_syntax_base_is(head->symbol, "rename")) {
        int n = vm_register_external_import_set(set->children[1], visible, max_visible);
        if (n < 0) return -1;
        if (eshkol_syntax_base_is(head->symbol, "only") || eshkol_syntax_base_is(head->symbol, "except")) {
            int kept = 0;
            for (int i = 0; i < n; ++i) {
                int listed = 0;
                for (int a = 2; a < set->n_children; ++a)
                    if (set->children[a]->type == N_SYMBOL &&
                        strcmp(set->children[a]->symbol, visible[i]) == 0) listed = 1;
                if ((eshkol_syntax_base_is(head->symbol, "only")) != listed) {
                    if (kept != i) visible[kept] = vm_name_keep(visible[i]);
                    kept++;
                }
            }
            return kept;
        }
        if (eshkol_syntax_base_is(head->symbol, "rename")) {
            for (int a = 2; a < set->n_children; ++a) {
                const Node* pair = set->children[a];
                if (pair->type != N_LIST || pair->n_children != 2 ||
                    pair->children[0]->type != N_SYMBOL ||
                    pair->children[1]->type != N_SYMBOL) continue;
                for (int i = 0; i < n; ++i) {
                    if (strcmp(visible[i], pair->children[0]->symbol) != 0) continue;
                    vm_register_import_binding(pair->children[1]->symbol, visible[i]);
                    visible[i] = vm_name_keep(pair->children[1]->symbol);
                }
            }
            return n;
        }
        const Node* prefix = set->children[set->n_children - 1];
        if (prefix->type != N_SYMBOL) return n;
        for (int i = 0; i < n; ++i) {
            const char* alias = vm_name_keepf("%s%s", prefix->symbol, visible[i]);
            vm_register_import_binding(alias, visible[i]);
            visible[i] = vm_name_keep(alias);
        }
        return n;
    }
    return max_visible;
}

/**
 * @brief Compile an R7RS `(import <import-set> …)` form.
 *
 * Resolution order matches the native front end (lib/frontend/library_registry.h):
 *   1. libraries this compilation unit defined earlier with `define-library`,
 *   2. the module search path.
 * A same-unit library's bindings are already top-level globals of this unit —
 * `define-library` spliced its body in — so importing one loads nothing; only
 * the aliases an import set asks for are emitted.
 */
static void compile_form_import(FuncChunk* c, Node* node, int tail) {
    (void)tail;
    int locals_at_start = c->n_locals;
    for (int i = 1; i < node->n_children; i++) {
        if (node->children[i]->type == N_STRING) {
            vm_compile_module_by_name(c, node->children[i]->string_data, 0, NULL, 0);
            continue;
        }
        const char* visible[64];
        if (vm_resolve_unit_import_set(node->children[i], visible, 64) >= 0) continue;
        const Node* lib = vm_import_set_library_datum(node->children[i]);
        char name[256];
        if (!vm_library_name_from_datum(lib, name, sizeof(name))) continue;
        if (vm_library_planned_later(name)) {
            /* The library exists in this unit but is written BELOW the import.
             * R7RS-small 5.6.1 defines a library by its `define-library` form,
             * so nothing is defined until that form has been read. Refusing
             * here is what keeps the VM from running a program both native
             * lanes reject — its body would otherwise still be spliced in
             * below, and the import would look like it had worked. */
            char msg[512];
            snprintf(msg, sizeof(msg),
                     "library '%s' is imported above its define-library form", name);
            vm_compile_error(msg,
                             "A library must be defined before it is imported "
                             "(R7RS-small 5.6.1); move the define-library above "
                             "the import, or put the library in its own file.");
            continue;
        }
        const char* exports[64];
        int n_exports = vm_compile_module_by_name(c, name, 1, exports, 64);
        if (n_exports >= 0)
            vm_register_external_import_set(node->children[i], exports, n_exports);
        /* Preserve the nested-prefix binding even when the inner import-set
         * is narrowed: the VM's fixed reader keeps the provider surface in a
         * separate array, so register the selected provider names directly. */
        const Node* spec = node->children[i];
        if (spec->type == N_LIST && spec->n_children >= 3 &&
            spec->children[0]->type == N_SYMBOL &&
            eshkol_syntax_base_is(spec->children[0]->symbol, "prefix") &&
            spec->children[spec->n_children - 1]->type == N_SYMBOL) {
            const Node* base = spec->children[1];
            const Node* only = (base->type == N_LIST && base->n_children >= 2 &&
                               base->children[0]->type == N_SYMBOL &&
                               eshkol_syntax_base_is(base->children[0]->symbol, "only"))
                ? base : NULL;
            const char* prefix = spec->children[spec->n_children - 1]->symbol;
            for (int e = 0; e < n_exports; ++e) {
                bool selected = only == NULL;
                if (only) {
                    for (int j = 2; j < only->n_children; ++j)
                        if (only->children[j]->type == N_SYMBOL &&
                            strcmp(only->children[j]->symbol, exports[e]) == 0)
                            selected = true;
                }
                if (selected) {
                    const char* alias = vm_name_keepf("%s%s", prefix, exports[e]);
                    vm_register_import_binding(alias, exports[e]);
                }
            }
        }
    }
    if (c->n_locals == locals_at_start) chunk_emit(c, OP_NIL, 0);
}

/**
 * @brief Compile an R7RS `(define-library (name …) <library-declaration> …)` form.
 *
 * The library's `begin` bodies are spliced into the unit exactly where the
 * form appears — the VM has one global top level, so that IS the library's
 * effect — and the library name is recorded afterwards, so it becomes
 * importable by the forms that follow and stays unresolvable to the forms
 * above it (R7RS-small 5.6.1).  `export` needs no code for the same reason
 * `provide` needs none: there is no visibility boundary to enforce.  An
 * `import` clause is resolved with the same order a top-level import uses,
 * before the name of the library being defined is registered, so a library
 * cannot import itself into existence.
 */
static void compile_form_define_library(FuncChunk* c, Node* node, int tail) {
    (void)tail;
    int locals_at_start = c->n_locals;

    char library_name[256];
    int named = vm_library_name_from_datum(node->children[1], library_name,
                                           sizeof(library_name));

    if (named && !eshkol_module_name_allowed(library_name)) {
        vm_compile_error("invalid library name", library_name);
        return;
    }
    if (named && eshkol_stdlib_module_path(library_name)) {
        vm_compile_error("library name belongs to the installed stdlib", library_name);
        return;
    }

    const char* exports[64];
    int n_exports = 0;

    for (int i = 2; i < node->n_children; i++) {
        Node* clause = node->children[i];
        if (!clause || clause->type != N_LIST || clause->n_children < 1) continue;
        Node* clause_head = clause->children[0];
        if (clause_head->type != N_SYMBOL) continue;

        if (eshkol_syntax_base_is(clause_head->symbol, "export")) {
            /* No code: the VM has no visibility boundary, so an export names
             * a binding that is already a global of this unit.  The list is
             * still recorded — it is the surface a later `(prefix …)` import
             * of this library builds its aliases over, and R7RS allows more
             * than one export clause, whose union is the library's surface. */
            for (int e = 1; e < clause->n_children && n_exports < 64; e++) {
                if (clause->children[e]->type != N_SYMBOL) continue;
                exports[n_exports] = vm_name_keep(clause->children[e]->symbol);
                n_exports++;
            }
            continue;
        }
        if (eshkol_syntax_base_is(clause_head->symbol, "import")) {
            /* Resolve, then discard the placeholder compile_form_import()
             * leaves for a caller that would POP it — this clause is not an
             * expression position. */
            int before = c->n_locals;
            compile_form_import(c, clause, 0);
            if (c->n_locals == before) chunk_emit(c, OP_POP, 0);
            continue;
        }
        if (eshkol_syntax_base_is(clause_head->symbol, "begin")) {
            /* Same stack discipline the top-level driver applies: a body form
             * that binds nothing leaves one value that has to be dropped, and
             * one that binds occupies its slot and must not be. */
            for (int b = 1; b < clause->n_children; b++) {
                int before = c->n_locals;
                compile_expr(c, clause->children[b], 0);
                if (c->n_locals == before) chunk_emit(c, OP_POP, 0);
                vm_commit_toplevel_bindings(c, before);
            }
            continue;
        }
        if (eshkol_syntax_base_is(clause_head->symbol, "include") ||
            eshkol_syntax_base_is(clause_head->symbol, "include-ci")) {
            /* `include` is already a VM form (it splices a file's forms into
             * the current unit); a library declaration means exactly that. */
            int before = c->n_locals;
            compile_expr(c, clause, 0);
            if (c->n_locals == before) chunk_emit(c, OP_POP, 0);
            continue;
        }
        /* Any other declaration (cond-expand, include-library-declarations)
         * is not part of the supported subset; ignore it rather than emit
         * bytecode whose meaning we cannot justify. */
    }

    if (named) {
        vm_unit_library_define(library_name, exports, n_exports);
        vm_drop_planned_library(library_name);
    }

    if (c->n_locals == locals_at_start) chunk_emit(c, OP_NIL, 0);
}

/** @brief Strip syntax colors from every symbol of @p node (ADR-0026). */
static void vm_decolor_tree(Node* node) {
    if (!node) return;
    if (node->type == N_SYMBOL)
        node->symbol[eshkol_syntax_base_length(node->symbol)] = '\0';
    for (int i = 0; i < node->n_children; ++i) vm_decolor_tree(node->children[i]);
}

/* Append formatted text to a growing heap buffer; returns 0 on failure. */
static int vm_record_src_append(char** buf, size_t* len, size_t* cap, const char* fmt, ...) {
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        int n = vsnprintf(*buf + *len, *cap - *len, fmt, ap);
        va_end(ap);
        if (n < 0) return 0;
        if (*len + (size_t)n < *cap) { *len += (size_t)n; return 1; }
        size_t ncap = (*cap) * 2 + (size_t)n + 64;
        char* nb = (char*)realloc(*buf, ncap);
        if (!nb) return 0;
        *buf = nb; *cap = ncap;
    }
}

/* Compile one generated definition written as source text. */
static void vm_compile_generated_define(FuncChunk* c, const char* source) {
    Node* def = parse_sexp_from_string(source);
    if (!def) {
        vm_compile_error("define-record-type: internal lowering did not parse", NULL);
        return;
    }
    compile_expr(c, def, 0);
    free_node(def);
}

/*
 * `(define-record-type type (ctor field ...) pred (field accessor [mutator]) ...)`
 * is the native lowering, spelled as definitions (parser.cpp, R7RS wave 3):
 *
 *   (define (ctor f ...) (vector 'type f ...))
 *   (define (pred obj) (if (vector? obj)
 *                          (if (> (vector-length obj) 0)
 *                              (equal? (vector-ref obj 0) 'type) #f) #f))
 *   (define (accessor obj) (if (pred obj) (vector-ref obj i)
 *                              (error "accessor: not a type record" obj)))
 *   (define (mutator obj v) (if (pred obj) (vector-set! obj i v)
 *                               (error "mutator: not a type record" obj)))
 *
 * where i is the field's position in the constructor plus one (index 0 is
 * the tag). The VM used to tag with a string, answer `vector?` for the
 * predicate and index fields by their declaration order (SW-249), so a
 * plain vector passed the predicate, two record types could not be told
 * apart, and a constructor listing fields in another order read the wrong
 * slot.
 */
static void compile_form_define_record_type(FuncChunk* c, Node* node, int tail) {
    (void)tail;
    /* define-record-type defines names, and a definition a template
     * introduces defines the name as written (ADR-0026). */
    for (int i = 1; i < node->n_children; ++i) vm_decolor_tree(node->children[i]);
    Node* type_node = node->children[1];
    const char* type_name =
        type_node->type == N_SYMBOL ? type_node->symbol :
        (type_node->type == N_LIST && type_node->n_children > 0 &&
         type_node->children[0]->type == N_SYMBOL) ? type_node->children[0]->symbol : NULL;
    Node* ctor = node->children[2];
    Node* pred = node->children[3];
    const char* pred_name = pred->type == N_SYMBOL ? pred->symbol : NULL;
    if (!type_name) {
        vm_compile_error("define-record-type: the type name must be an identifier", NULL);
        return;
    }

    size_t cap = 256, len = 0;
    char* src = (char*)malloc(cap);
    if (!src) { vm_compile_error("define-record-type: out of memory", NULL); return; }
#define REC_SRC(...) do { len = 0; src[0] = '\0'; \
        if (!vm_record_src_append(&src, &len, &cap, __VA_ARGS__)) goto oom; } while (0)
#define REC_ADD(...) do { if (!vm_record_src_append(&src, &len, &cap, __VA_ARGS__)) goto oom; } while (0)

    /* Constructor. */
    if (ctor->type == N_LIST && ctor->n_children >= 1 && ctor->children[0]->type == N_SYMBOL) {
        REC_SRC("(define (%s", ctor->children[0]->symbol);
        for (int i = 1; i < ctor->n_children; i++) REC_ADD(" %s", ctor->children[i]->symbol);
        REC_ADD(") (vector '%s", type_name);
        for (int i = 1; i < ctor->n_children; i++) REC_ADD(" %s", ctor->children[i]->symbol);
        REC_ADD("))");
        vm_compile_generated_define(c, src);
    }

    /* Predicate. */
    if (pred_name) {
        REC_SRC("(define (%s obj) (if (vector? obj) (if (> (vector-length obj) 0)"
                " (equal? (vector-ref obj 0) '%s) #f) #f))", pred_name, type_name);
        vm_compile_generated_define(c, src);
    }

    /* Accessors and mutators. */
    for (int i = 4; i < node->n_children; i++) {
        Node* spec = node->children[i];
        if (spec->type != N_LIST || spec->n_children < 2 || spec->children[0]->type != N_SYMBOL)
            continue;
        const char* field = spec->children[0]->symbol;
        int index = -1;
        if (ctor->type == N_LIST)
            for (int k = 1; k < ctor->n_children; k++)
                if (ctor->children[k]->type == N_SYMBOL &&
                    strcmp(ctor->children[k]->symbol, field) == 0) { index = k; break; }
        if (index < 0) index = i - 4 + 1;   /* not a constructor field */
        if (spec->children[1]->type == N_SYMBOL) {
            const char* acc = spec->children[1]->symbol;
            if (pred_name)
                REC_SRC("(define (%s obj) (if (%s obj) (vector-ref obj %d)"
                        " (error \"%s: not a %s record\" obj)))",
                        acc, pred_name, index, acc, type_name);
            else
                REC_SRC("(define (%s obj) (vector-ref obj %d))", acc, index);
            vm_compile_generated_define(c, src);
        }
        if (spec->n_children >= 3 && spec->children[2]->type == N_SYMBOL) {
            const char* mut = spec->children[2]->symbol;
            if (pred_name)
                REC_SRC("(define (%s obj val) (if (%s obj) (vector-set! obj %d val)"
                        " (error \"%s: not a %s record\" obj)))",
                        mut, pred_name, index, mut, type_name);
            else
                REC_SRC("(define (%s obj val) (vector-set! obj %d val))", mut, index);
            vm_compile_generated_define(c, src);
        }
    }
#undef REC_SRC
#undef REC_ADD
    free(src);
    return;
oom:
    free(src);
    vm_compile_error("define-record-type: out of memory", NULL);
}

/** @brief Compile a `(parameterize ((param value)...) body...)` special
 *         form.  Parameter and value expressions are first evaluated into
 *         locals, then every converter is run exactly once before any
 *         dynamic binding is installed.  This mirrors the native lowering:
 *         a converter that raises cannot leave a partially-bound parameter
 *         stack, and cleanup never re-evaluates a parameter expression. */
static void compile_form_parameterize(FuncChunk* c, Node* node, int tail) {
    Node* bindings = node->children[1];
    int saved_locals = c->n_locals;
    int n_bindings = bindings->n_children;

    if (bindings->type != N_LIST || bindings->is_vector) {
        vm_compile_error("parameterize: invalid binding list", NULL);
        return;
    }
    /* One parameter, raw value and converted value slot per binding; the
     * binding count has no fixed ceiling. */
    int* binding_slots = (int*)malloc((size_t)(n_bindings > 0 ? n_bindings : 1) *
                                      3 * sizeof(int));
    if (!binding_slots) {
        vm_compile_error("parameterize: unable to allocate binding slots", NULL);
        return;
    }
    int* parameter_slots = binding_slots;
    int* raw_value_slots = binding_slots + n_bindings;
    int* converted_value_slots = binding_slots + 2 * n_bindings;
    c->scope_depth++;
    for (int i = 0; i < n_bindings; i++) {
        Node* binding = bindings->children[i];
        if (binding->type != N_LIST || binding->is_vector || binding->n_children != 2) {
            vm_compile_error("parameterize: expected a parameter and value", NULL);
            c->n_locals = saved_locals;
            c->scope_depth--;
            free(binding_slots);
            return;
        }
        compile_expr(c, binding->children[0], 0);
        parameter_slots[i] = add_operand_local(c);
        compile_expr(c, binding->children[1], 0);
        raw_value_slots[i] = add_operand_local(c);
    }
    if (n_bindings == 0) {
        vm_compile_scope_body(c, node, 2, saved_locals, tail);
        c->scope_depth--;
        free(binding_slots);
        return;
    }

    /* Converters run after all binding expressions but before the first push.
     * Native 705 is deliberately separate from 702 so it is impossible for
     * a binding to be converted twice. */
    for (int i = 0; i < n_bindings; i++) {
        chunk_emit(c, OP_GET_LOCAL, parameter_slots[i]);
        chunk_emit(c, OP_GET_LOCAL, raw_value_slots[i]);
        chunk_emit(c, OP_NATIVE_CALL, 705); /* parameter-convert */
        converted_value_slots[i] = add_temporary_local(c, "__parameterize_value__");
    }

    /* Enter every binding.  Native 702 records a parameter cleanup entry in
     * the VM wind stack, so exceptions and continuation escapes pop in LIFO
     * order before enclosing dynamic-wind after thunks run. */
    for (int i = 0; i < n_bindings; i++) {
        chunk_emit(c, OP_GET_LOCAL, parameter_slots[i]);
        chunk_emit(c, OP_GET_LOCAL, converted_value_slots[i]);
        chunk_emit(c, OP_NATIVE_CALL, 702); /* parameterize-push */
        chunk_emit(c, OP_POP, 0);
    }

    /* A tail call would bypass the mandatory pop sequence, so a bound body
     * is never compiled in tail position. */
    for (int i = 2; i < node->n_children; i++) {
        if (i > 2 && !vm_is_definition_form(node->children[i - 1]))
            chunk_emit(c, OP_POP, 0);
        compile_expr(c, node->children[i], 0);
    }

    /* Pop each stored parameter in reverse order without re-evaluation. */
    for (int i = n_bindings - 1; i >= 0; i--) {
        chunk_emit(c, OP_GET_LOCAL, parameter_slots[i]);
        chunk_emit(c, OP_NATIVE_CALL, 703); /* parameterize-pop */
        chunk_emit(c, OP_POP, 0);
    }

    int n_locals = c->n_locals - saved_locals;
    if (n_locals > 0) chunk_emit(c, OP_POPN, n_locals);
    c->n_locals = saved_locals;
    c->scope_depth--;
    free(binding_slots);
}

/** @brief Emit an exact/minimum arity check for a values packet in
 *         @p result_slot.  Native 656 accepts `(packet min max)`, where -1
 *         means no upper bound, and returns the packet unchanged. */
static void compile_validate_values_arity(FuncChunk* c, int result_slot,
                                          int min_count, int max_count) {
    chunk_emit(c, OP_GET_LOCAL, result_slot);
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(min_count)));
    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(max_count)));
    chunk_emit(c, OP_NATIVE_CALL, 656);
    chunk_emit(c, OP_POP, 0);
}

/**
 * @brief Bind a producer result already stored in @p result_slot to R7RS
 *        values formals.  A symbol captures all values as a proper list;
 *        a fixed list requires an exact count; dotted formals require at
 *        least the fixed prefix and bind the remainder as a proper list.
 */
static void compile_bind_values_formals(FuncChunk* c, int result_slot,
                                        Node* formals, Node* box_scope[],
                                        int n_box_scope) {
    if (!formals) return;
    if (formals->type == N_SYMBOL) {
        chunk_emit(c, OP_GET_LOCAL, result_slot);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
        chunk_emit(c, OP_NATIVE_CALL, 655);
        if (needs_local_boxing(box_scope, n_box_scope, formals->symbol))
            chunk_emit(c, OP_VEC_CREATE, 1);
        add_local(c, formals->symbol);
        if (needs_local_boxing(box_scope, n_box_scope, formals->symbol))
            c->locals[c->n_locals - 1].boxed = 1;
        return;
    }
    if (formals->type != N_LIST) {
        fprintf(stderr, "ERROR: values formals must be a symbol or list\n");
        return;
    }

    int dot = -1;
    for (int i = 0; i < formals->n_children; i++) {
        if (vm_is_dot(formals->children[i])) { dot = i; break; }
    }
    int fixed = dot >= 0 ? dot : formals->n_children;
    Node* rest = NULL;
    if (dot >= 0) {
        if (dot + 2 != formals->n_children ||
            formals->children[dot + 1]->type != N_SYMBOL) {
            fprintf(stderr, "ERROR: malformed dotted values formals\n");
            return;
        }
        rest = formals->children[dot + 1];
    }

    compile_validate_values_arity(c, result_slot, fixed, rest ? -1 : fixed);
    for (int i = 0; i < fixed; i++) {
        if (formals->children[i]->type != N_SYMBOL) {
            fprintf(stderr, "ERROR: values formal must be an identifier\n");
            continue;
        }
        chunk_emit(c, OP_GET_LOCAL, result_slot);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
        chunk_emit(c, OP_NATIVE_CALL, 651);
        if (needs_local_boxing(box_scope, n_box_scope, formals->children[i]->symbol))
            chunk_emit(c, OP_VEC_CREATE, 1);
        add_local(c, formals->children[i]->symbol);
        if (needs_local_boxing(box_scope, n_box_scope, formals->children[i]->symbol))
            c->locals[c->n_locals - 1].boxed = 1;
    }
    if (rest) {
        chunk_emit(c, OP_GET_LOCAL, result_slot);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(fixed)));
        chunk_emit(c, OP_NATIVE_CALL, 655);
        if (needs_local_boxing(box_scope, n_box_scope, rest->symbol))
            chunk_emit(c, OP_VEC_CREATE, 1);
        add_local(c, rest->symbol);
        if (needs_local_boxing(box_scope, n_box_scope, rest->symbol))
            c->locals[c->n_locals - 1].boxed = 1;
    }
}

/** @brief Compile `(define-values formals producer)` with a single producer
 *         evaluation and full fixed/rest/zero-value semantics. */
static void compile_form_define_values(FuncChunk* c, Node* node) {
    /* Top-level definitions a template introduces define the names as
     * written (ADR-0026). */
    if (c->enclosing == NULL && c->scope_depth == 0) vm_decolor_tree(node->children[1]);
    compile_expr(c, node->children[2], 0);
    int result_slot = add_temporary_local(c, "__define_values_result__");
    compile_bind_values_formals(c, result_slot, node->children[1], NULL, 0);
}

/**
 * @brief Compile `let-values` or `let*-values`.  `let-values` evaluates every
 *        producer before introducing any binding; `let*-values` introduces
 *        each binding before compiling the next producer.  Both retain the
 *        producer packets as scoped temporaries and remove all temporaries and
 *        bindings with one OP_POPN after the body result is produced.
 */
static void compile_form_let_values(FuncChunk* c, Node* node, int tail,
                                    int sequential) {
    Node* bindings_list = node->children[1];
    int saved_locals = c->n_locals;
    int binding_cap = bindings_list && bindings_list->n_children > 0
        ? bindings_list->n_children : 1;
    int* result_slots = (int*)malloc((size_t)binding_cap * sizeof(*result_slots));
    Node** formals = (Node**)malloc((size_t)binding_cap * sizeof(*formals));
    int n_bindings = 0;
    c->scope_depth++;

    for (int b = 0; b < bindings_list->n_children; b++) {
        Node* binding = bindings_list->children[b];
        if (binding->type != N_LIST || binding->n_children != 2) continue;
        compile_expr(c, binding->children[1], 0);
        result_slots[n_bindings] = add_temporary_local(c, "__let_values_result__");
        formals[n_bindings] = binding->children[0];
        n_bindings++;
        if (sequential) {
            int n_scope = (node->n_children > 2 ? node->n_children - 2 : 0) +
                (bindings_list->n_children - b - 1);
            Node** scope = n_scope ?
                (Node**)malloc((size_t)n_scope * sizeof(*scope)) : NULL;
            int si = 0;
            for (int j = b + 1; j < bindings_list->n_children; j++) {
                Node* later = bindings_list->children[j];
                scope[si++] = (later->type == N_LIST && later->n_children == 2)
                    ? later->children[1] : NULL;
            }
            for (int j = 2; j < node->n_children; j++)
                scope[si++] = node->children[j];
            compile_bind_values_formals(c, result_slots[n_bindings - 1],
                                        formals[n_bindings - 1], scope, si);
            free(scope);
        }
    }
    if (!sequential) {
        int n_scope = node->n_children > 2 ? node->n_children - 2 : 0;
        Node** scope = n_scope ?
            (Node**)malloc((size_t)n_scope * sizeof(*scope)) : NULL;
        for (int j = 2; j < node->n_children; j++)
            scope[j - 2] = node->children[j];
        for (int i = 0; i < n_bindings; i++)
            compile_bind_values_formals(c, result_slots[i], formals[i],
                                        scope, n_scope);
        free(scope);
    }

    vm_compile_scope_body(c, node, 2, saved_locals, tail);
    c->scope_depth--;
    free(result_slots);
    free(formals);
}

/**
 * @brief Compile a `(with-exception-handler handler thunk)` special form.
 *
 * The handler is evaluated first (R7RS evaluates both operands before the
 * call) and stays on the operand stack just below the handler frame, so
 * raise-continuable can call it in place (native 2244 marks the frame as
 * having one). PUSH_HANDLER then guards a call to the 0-arg @p thunk;
 * POP_HANDLER on normal exit, then the handler slot is dropped beneath the
 * result. On a non-continuable raise the VM restores the stack to the
 * frame's sp, leaving the handler on top: it is called with the exception
 * (OP_GET_EXN) as a regular (never tail) call, so it keeps its own frame for
 * upvalue access (e.g. a captured call/cc continuation), and if it returns,
 * the R7RS secondary condition is raised.
 */
static void compile_form_with_exception_handler(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    int saved_locals = c->n_locals;
    compile_expr(c, node->children[1], 0);   /* the handler procedure */
    add_temporary_local(c, "__handler__");
    int handler_patch = c->code_len;
    chunk_emit(c, OP_PUSH_HANDLER, 0);
    chunk_emit(c, OP_NATIVE_CALL, 2244);     /* %handler-procedure! */
    chunk_emit(c, OP_POP, 0);

    /* Call thunk (0-arg function) */
    compile_expr(c, node->children[2], 0);
    chunk_emit(c, OP_CALL, 0);

    /* Normal exit: drop the handler slot beneath the thunk's value. */
    chunk_emit(c, OP_POP_HANDLER, 0);
    chunk_emit(c, OP_POPN, 1);
    int end_patch = c->code_len;
    chunk_emit(c, OP_JUMP, 0);

    /* Exception: the stack is back at the frame's sp, handler on top. */
    patch(c, handler_patch, OP_PUSH_HANDLER, c->code_len);
    chunk_emit(c, OP_GET_EXN, 0);           /* push exn from VM register */
    chunk_emit(c, OP_CALL, 1);
    chunk_emit(c, OP_RAISE_SECONDARY, 0);

    patch(c, end_patch, OP_JUMP, c->code_len);
    c->n_locals = saved_locals;
    return;
}

/**
 * @brief Compile an R7RS `(guard (var clause...) body...)` special form.
 *        The handler is compiled as its own closure taking the exception
 *        value as its sole parameter (own frame, so let/define/nested
 *        exprs inside it get self-consistent local slot numbering); see
 *        the detailed PUSH_HANDLER/POP_HANDLER bytecode layout comment
 *        below. Clauses are tried like `cond`, with a bare `(var ...)`
 *        (no clauses) falling back to compiling just the guard's own tail
 *        expression. A tail-position guard body permits direct self-tail
 *        recursion; mutual calls remain ordinary so this form does not lose
 *        its handler before the callee runs.
 */
static void compile_form_guard(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head;
    Node* clause_list = node->children[1]; /* (var (test handler) ...) */
    if (clause_list->type != N_LIST || clause_list->n_children < 1) {
        compile_expr(c, node->children[node->n_children - 1], tail);
        return;
    }
    /* CORRECT ARCHITECTURE: the guard handler is compiled as a closure
     * that takes the exception value as its sole parameter. This gives it
     * its own call frame with a known fp, so let/define/nested expressions
     * inside the handler have self-consistent local slot numbering.
     *
     * Compilation:
     *   PUSH_HANDLER handler_addr
     *   <body>
     *   POP_HANDLER
     *   JUMP end
     * handler_addr:
     *   GET_EXN                    ; push exception from VM register
     *   CLOSURE handler_func       ; push handler closure (takes 1 param: exn)
     *   ; swap so stack = [closure, exn] for CALL 1
     *   ; actually: push closure first, then GET_EXN
     *   CALL 1                     ; call handler_closure(exn)
     *   JUMP end
     *
     * handler_func body: (exn is local 0)
     *   compile clause tests and bodies with exn as a normal local parameter
     */
    char* exn_name = clause_list->children[0]->symbol;
    int saved_locals = c->n_locals;

    /* Emit PUSH_HANDLER */
    int handler_patch = c->code_len;
    chunk_emit(c, OP_PUSH_HANDLER, 0);

    /* A guard in tail position is an Eshkol extension: its direct
     * self-recursive body call may reuse the VM frame. Restrict the tail
     * opcode to that direct self call so a mutual call remains an ordinary
     * call and the guard handler remains catchable for the callee. */
    int saved_guard_self_tail_only = c->guard_self_tail_only;
    int saved_guard_pop_on_self_tail = c->guard_pop_on_self_tail;
    c->guard_self_tail_only = tail && c->function_name != NULL;
    if (c->guard_self_tail_only && vm_guard_is_collapsible(c, clause_list))
        c->guard_pop_on_self_tail++;
    /* A guard body is a lexical body just like let/lambda: internal defines
     * stay live for later body forms, then are removed while preserving the
     * body's result. Merely suppressing POP for a define leaves those locals
     * between an enclosing call's callee/arguments and makes the subsequent
     * CALL read a local value as its function (SW-86b). */
    int saved_body_locals = c->n_locals;
    c->scope_depth++;
    vm_compile_scope_body(c, node, 2, saved_body_locals, tail);
    c->scope_depth--;
    c->guard_self_tail_only = saved_guard_self_tail_only;
    c->guard_pop_on_self_tail = saved_guard_pop_on_self_tail;

    /* Normal exit */
    chunk_emit(c, OP_POP_HANDLER, 0);
    int end_patch = c->code_len;
    chunk_emit(c, OP_JUMP, 0);

    /* Compile handler as a closure with exn as parameter 0 */
    FuncChunk handler_func; chunk_init_arrays(&handler_func);
    handler_func.enclosing = c;
    handler_func.param_count = 1;
    handler_func.function_name = c->function_name;
    handler_func.guard_self_tail_only = c->function_name != NULL;
    add_local(&handler_func, exn_name); /* exn is local 0 */

    /* A handler-clause tail call may replace the enclosing activation only
     * when the guard expression itself is in tail position. Otherwise its
     * result must return through the suspended guard continuation (for example
     * a guard used as an argument to equal? at top level). */
    /* Compile clauses inside the handler function */
    for (int ci = 1; ci < clause_list->n_children; ci++) {
        Node* clause = clause_list->children[ci];
        if (clause->type != N_LIST || clause->n_children < 1) continue;
        if (clause->children[0]->type == N_SYMBOL && eshkol_syntax_base_is(clause->children[0]->symbol, "else")) {
            for (int j = 1; j < clause->n_children; j++) {
                if (j < clause->n_children - 1) { compile_expr(&handler_func, clause->children[j], 0); chunk_emit(&handler_func, OP_POP, 0); }
                else compile_expr(&handler_func, clause->children[j], tail);
            }
            chunk_emit(&handler_func, OP_RETURN, 0);
            break;
        }
        /* R7RS 4.2.7: guard clauses ARE cond clauses, so all three shapes are
         * legal, not just (test body ...):
         *
         *   (test)          value is the TEST's own value
         *   (test => recv)  value is (recv <the test's value>)
         *   (test body ...) value is the last body expression
         *
         * Only the last was compiled here. `(test)` fell through the body
         * loop and left OP_RETURN with nothing pushed for it; `=>` compiled
         * the literal identifier `=>` as an ordinary body expression. Both
         * are silent wrong answers with no diagnostic. The DUP/JUMP_IF_FALSE
         * shape below is the same one compile_form_cond() already uses for
         * its no-body clause, so the two clause readers stay in step.
         * (Ledger: SW-78 arrow, SW-79 test-only.) */
        int is_arrow = (clause->n_children == 3 &&
                        clause->children[1]->type == N_SYMBOL &&
                        eshkol_syntax_base_is(clause->children[1]->symbol, "=>"));
        int is_test_only = (clause->n_children == 1);
        int saved_clause_locals = handler_func.n_locals;

        compile_expr(&handler_func, clause->children[0], 0);
        if (is_arrow || is_test_only) {
            /* Both shapes need the test's VALUE, and OP_JUMP_IF_FALSE consumes
             * exactly one stack slot on both paths, so keep a copy: the truthy
             * path uses the survivor, the fall-through path pops it. */
            chunk_emit(&handler_func, OP_DUP, 0);
        }
        /* `n_locals` in this compiler is the stack-depth counter (the generic
         * call path does `compile_expr(arg); add_local(...)` per argument), so
         * claiming the slot HERE — with the test value on top and nothing
         * emitted since — makes `tmp` exactly the frame offset that value
         * already occupies. Claiming it after a SET_LOCAL/pop instead would
         * alias the slot the receiver is about to be pushed into, which is
         * what the first cut of this fix did. */
        int arrow_tmp = -1;
        if (is_arrow) arrow_tmp = add_temporary_local(&handler_func, "__guard_arrow_test__");
        int jnext = handler_func.code_len;
        chunk_emit(&handler_func, OP_JUMP_IF_FALSE, 0);
        if (is_test_only) {
            /* TOS is already the test's value — that IS the clause's value. */
        } else if (is_arrow) {
            /* Evaluate the receiver only now (R7RS: not evaluated when the
             * test is false), then re-push the test value on top of it so the
             * stack reads [.., receiver, argument] for OP_CALL 1, which takes
             * its callee from sp-argc-1. The stale copy underneath is
             * discarded by OP_RETURN, which resets sp to fp-1 regardless. */
            compile_expr(&handler_func, clause->children[2], 0);
            chunk_emit(&handler_func, OP_GET_LOCAL, arrow_tmp);
            chunk_emit(&handler_func, OP_CALL, 1);
        } else {
            for (int j = 1; j < clause->n_children; j++) {
                if (j < clause->n_children - 1) { compile_expr(&handler_func, clause->children[j], 0); chunk_emit(&handler_func, OP_POP, 0); }
                else compile_expr(&handler_func, clause->children[j], tail);
            }
        }
        chunk_emit(&handler_func, OP_RETURN, 0);
        patch(&handler_func, jnext, OP_JUMP_IF_FALSE, handler_func.code_len);
        if (is_arrow || is_test_only) {
            chunk_emit(&handler_func, OP_POP, 0); /* falsy: discard the copy */
        }
        /* Back to the pre-clause depth for the next clause, so a later
         * clause's test lands on the slot its own add_local would name. */
        handler_func.n_locals = saved_clause_locals;
    }
    /* If no clause matched: re-raise */
    chunk_emit(&handler_func, OP_GET_LOCAL, 0); /* push exn */
    chunk_emit(&handler_func, OP_NATIVE_CALL, 130); /* re-raise */
    chunk_emit(&handler_func, OP_RETURN, 0);

    /* Inline handler function code into parent chunk */
    int* const_map_h = vm_alloc_const_map(handler_func.n_constants);
    if (!const_map_h) {
        vm_compile_error("unable to allocate handler constant map", NULL);
        chunk_free_arrays(&handler_func);
        return;
    }
    for (int i = 0; i < handler_func.n_constants; i++)
        const_map_h[i] = chunk_add_const(c, handler_func.constants[i]);
    int hfunc_const = chunk_add_const(c, INT_VAL(0)); /* placeholder */

    /* Handler dispatch code: CLOSURE + CALL */
    patch(c, handler_patch, OP_PUSH_HANDLER, c->code_len);
    int hjover = c->code_len;
    chunk_emit(c, OP_JUMP, 0); /* jump over inlined handler body */

    int hfunc_pc = c->code_len;
    c->constants[hfunc_const].as.i = hfunc_pc;

    /* Copy handler function code with remapping.
     *
     * A `lambda` written inside a guard CLAUSE compiles into handler_func with
     * its body emitted inline and its entry pc stored in a CONSTANT, which
     * OP_CLOSURE names by index. The loop below used to remap that index but
     * never the pc it points at — and the pc is relative to handler_func,
     * which is about to be relocated to hfunc_pc. So every closure built
     * inside a guard clause pointed at whatever happened to live at its
     * unrelocated offset near the start of the program.
     *
     * It did not crash: it silently produced a callable that runs the wrong
     * code. `(define f (guard (e (#t (lambda (x) (+ x 100)))) (raise 1)))`
     * then `(f 1)` answered 1 instead of 101, exit 0. The `=>` receiver form
     * is what finally made it loud — an arrow clause CALLS the closure
     * immediately, so a lambda receiver re-entered the top of the program and
     * ran until STACK OVERFLOW instead of quietly returning a wrong value.
     * (Ledger: SW-83.)
     *
     * relocated[] keeps the += idempotent: two OP_CLOSURE instructions may
     * share one constant, and adding hfunc_pc twice would be a fresh bug of
     * exactly the same shape. */
    unsigned char* reloc_seen = (unsigned char*)calloc((size_t)c->n_constants, 1);
    if (!reloc_seen) {
        vm_compile_error("unable to allocate guard closure relocation map", NULL);
        free(const_map_h);
        chunk_free_arrays(&handler_func);
        return;
    }
    for (int i = 0; i < handler_func.code_len; i++) {
        Instr fi = handler_func.code[i];
        if (fi.op == OP_CONST) fi.operand = const_map_h[fi.operand];
        if (fi.op == OP_JUMP || fi.op == OP_JUMP_IF_FALSE || fi.op == OP_LOOP || fi.op == OP_PUSH_HANDLER)
            fi.operand += hfunc_pc;
        if (fi.op == OP_CLOSURE || fi.op == OP_CLOSURE_LONG) {
            int mapped = const_map_h[vm_closure_const_index(fi)];
            if (!reloc_seen[mapped]) {
                c->constants[mapped].as.i += hfunc_pc;
                reloc_seen[mapped] = 1;
            }
            vm_remap_closure_constant(&fi, const_map_h);
        }
        chunk_emit_instr(c, fi);
    }
    free(reloc_seen);

    patch(c, hjover, OP_JUMP, c->code_len);

    /* Emit: push handler closure, push exn, CALL 1 */
    int n_hf_upvals = handler_func.n_upvalues;
    for (int i = 0; i < n_hf_upvals; i++)
        chunk_emit(c, handler_func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                   handler_func.upvalues[i].enclosing_slot);
    chunk_emit_closure(c, hfunc_const, n_hf_upvals);
    chunk_emit(c, OP_GET_EXN, 0);
    chunk_emit(c, OP_CALL, 1);

    /* end label */
    patch(c, end_patch, OP_JUMP, c->code_len);

    free(const_map_h);
    chunk_free_arrays(&handler_func);
    c->n_locals = saved_locals;
    return;
}

/* Give each wind entry its own closure identity, even when multiple extents
 * share a callback. The wrapper also lets the unwinder call any VM procedure. */
static void compile_wind_callback(FuncChunk* c, int slot) {
    int jump = placeholder(c);
    int fn = chunk_add_const(c, INT_VAL(VM_PACK_FUNC_ARITY(c->code_len, 0)));
    chunk_emit(c, OP_GET_UPVALUE, 0);
    chunk_emit(c, OP_TAIL_CALL, 0);
    chunk_emit(c, OP_RETURN, 0);
    patch(c, jump, OP_JUMP, c->code_len);
    chunk_emit(c, OP_GET_LOCAL, slot);
    chunk_emit_closure(c, fn, 1);
}

static void compile_form_dynamic_wind(FuncChunk* c, Node* node) {
    int saved_locals = c->n_locals;
    compile_operands_tracked(c, node, 1, 3);

    compile_wind_callback(c, saved_locals);
    int before = add_operand_local(c);
    compile_wind_callback(c, saved_locals + 2);
    int after = add_operand_local(c);

    chunk_emit(c, OP_GET_LOCAL, before);
    chunk_emit(c, OP_CALL, 0);
    chunk_emit(c, OP_POP, 0);
    chunk_emit(c, OP_GET_LOCAL, before);
    chunk_emit(c, OP_GET_LOCAL, after);
    chunk_emit(c, OP_WIND_PUSH, 0);

    chunk_emit(c, OP_GET_LOCAL, saved_locals + 1);
    chunk_emit(c, OP_CALL, 0);
    chunk_emit(c, OP_WIND_POP, 0);
    chunk_emit(c, OP_GET_LOCAL, after);
    chunk_emit(c, OP_CALL, 0);
    chunk_emit(c, OP_POP, 0);

    chunk_emit(c, OP_POPN, c->n_locals - saved_locals);
    c->n_locals = saved_locals;
}

/** @brief Is stack slot @p slot of chunk @p c the live binding of a `do`
 *         variable? Such a binding is rebound to a fresh location on every
 *         iteration (R7RS 4.2.4), so a top-level closure must capture its
 *         current value (a box when it is mutated) and never open the slot
 *         itself: an open slot would follow the variable into later
 *         iterations. */
static int vm_slot_is_iteration_binding(const FuncChunk* c, int slot) {
    for (int li = c->n_locals - 1; li >= 0; li--)
        if (c->locals[li].slot == slot) return c->locals[li].iteration_binding;
    return 0;
}

/** @brief Compile `(delay expr)` / `(delay-force expr)`: builds
 *         a zero-argument thunk closure computing @p expr, inlines its
 *         bytecode into @p c, and packages it as a tagged 3-slot promise
 *         `[state thunk cached]`. State 0 is ordinary delay, state 2 is the
 *         iterative delay-force trampoline, and state 1 is memoized. */
static void compile_form_delay(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    int force_through = is_sym(head, "delay-force");
    (void)tail;
    FuncChunk func; chunk_init_arrays(&func);
    func.enclosing = c;
    func.param_count = 0;
    compile_expr(&func, node->children[1], 1);
    chunk_emit(&func, OP_RETURN, 0);

    int cfunc = chunk_add_const(c, INT_VAL(0));
    int jover = placeholder(c);
    int func_start = c->code_len;
    c->constants[cfunc].as.i = func_start;

    int* const_map = vm_alloc_const_map(func.n_constants);
    if (!const_map) {
        vm_compile_error("unable to allocate closure constant map", NULL);
        chunk_free_arrays(&func);
        return;
    }
    for (int i = 0; i < func.n_constants; ++i)
        const_map[i] = chunk_add_const(c, func.constants[i]);
    for (int i = 0; i < func.code_len; ++i) {
        if (func.code[i].op == OP_CLOSURE || func.code[i].op == OP_CLOSURE_LONG) {
            int child_ci = vm_closure_const_index(func.code[i]);
            c->constants[const_map[child_ci]].as.i += func_start;
        }
    }
    for (int i = 0; i < func.code_len; ++i) {
        Instr instr = func.code[i];
        if (instr.op == OP_CONST) instr.operand = const_map[instr.operand];
        if (instr.op == OP_JUMP || instr.op == OP_JUMP_IF_FALSE ||
            instr.op == OP_LOOP || instr.op == OP_PUSH_HANDLER)
            instr.operand += func_start;
        if (instr.op == OP_CLOSURE || instr.op == OP_CLOSURE_LONG)
            vm_remap_closure_constant(&instr, const_map);
        chunk_emit_instr(c, instr);
    }
    patch(c, jover, OP_JUMP, c->code_len);

    /* Stack: state, captured thunk, cached-null. */
    chunk_emit(c, OP_CONST,
               chunk_add_const(c, INT_VAL(force_through ? 2 : 0)));
    int n_upvalues = func.n_upvalues;
    for (int i = 0; i < n_upvalues; ++i) {
        chunk_emit(c, func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                   func.upvalues[i].enclosing_slot);
    }
    chunk_emit_closure(c, cfunc, n_upvalues);

    /* Preserve mutable top-level captures and relayed enclosing upvalues in
     * exactly the same way as an ordinary lambda closure. */
    if (c->enclosing == NULL) {
        for (int i = 0; i < n_upvalues; ++i) {
            if (!func.upvalues[i].is_local) continue;
            if (vm_slot_is_iteration_binding(c, func.upvalues[i].enclosing_slot)) continue;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, 151);
            chunk_emit(c, OP_POP, 0);
        }
    } else {
        for (int i = 0; i < n_upvalues; ++i) {
            if (func.upvalues[i].is_local) continue;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, 252);
            chunk_emit(c, OP_POP, 0);
        }
    }

    free(const_map);
    chunk_emit(c, OP_NIL, 0);
    chunk_emit(c, OP_VEC_CREATE, 3);
    chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_PROMISE_CREATE);
    chunk_free_arrays(&func);
    return;
}

/**
 * @brief Compile the body expressions of a binding form (children
 *        [@p body_start, n_children)) and retire the lexical scope that was
 *        opened when @p saved_locals was captured.
 *
 * THE DEFECT THIS CLOSES (SW-62 companion). Every `let`-family form used to
 * decide how many locals to pop BEFORE compiling its body:
 *
 *     int n_let_locals = c->n_locals - saved_locals;   // bindings only
 *     ...compile body...
 *     if (n_let_locals > 0) chunk_emit(c, OP_POPN, n_let_locals);
 *     c->n_locals = saved_locals;
 *
 * An internal `define` in the body calls add_local() and leaves its value on
 * the VM stack as that local, so the count taken before the body is short by
 * one per internal define. The form then returned with those cells still on
 * the stack while `c->n_locals` was rolled back, and from that point on the
 * compiler's slot numbering was ahead of the runtime stack for the whole
 * enclosing chunk. It was silent, not a crash:
 *
 *     (let () (define y 6) y)
 *     (let ((z 5)) (display z))       ; VM printed #(6), native 5
 *
 * and the same skew made a later `do` loop read its loop variable from the
 * wrong cell, so `(do ((x 8)) ((= x 18) x) ...)` never reached its exit test
 * and hung (tests/continuations/assignment_guard_binding_forms.esk::vm).
 *
 * The pop count is therefore taken AFTER the body, and `c->tail_cleanup` is
 * re-derived before each body expression so a tail call in a later expression
 * also unwinds the locals the earlier internal defines added.
 */
static void vm_compile_scope_body(FuncChunk* c, Node* node, int body_start,
                                  int saved_locals, int tail) {
    int prior_cleanup = c->tail_cleanup;
    vm_predeclare_scope_definitions(c, node, body_start);
    for (int i = body_start; i < node->n_children; i++) {
        c->tail_cleanup = prior_cleanup + (c->n_locals - saved_locals);
        int is_last = (i == node->n_children - 1);
        compile_expr(c, node->children[i], is_last ? tail : 0);
        if (vm_is_definition_form(node->children[i])) {
            if (is_last) chunk_emit(c, OP_VOID, 0);
        } else if (!is_last) {
            chunk_emit(c, OP_POP, 0);
        }
    }
    c->tail_cleanup = prior_cleanup;
    /* Scope cleanup: remove every local this scope introduced, keeping the
     * body result on top. A path that emitted OP_TAIL_CALL_POPN never reaches
     * this instruction. */
    int scoped_locals = c->n_locals - saved_locals;
    if (scoped_locals > 0) chunk_emit(c, OP_POPN, scoped_locals);
    c->n_locals = saved_locals;
}

/** @brief Compile a `(let ((var val)...) body...)` special form:
 *        evaluates each binding's value in the outer scope, boxing it in
 *        a 1-element vector (needs_boxing()) whenever it is `set!`-mutated,
 *        then compiles the body with those locals in scope. Assignment
 *        conversion is required even without a closure: call/cc restores
 *        control state, not the mutable location (SW-62). */
static void compile_form_let(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    int saved_locals = c->n_locals;
    c->scope_depth++;

    /* Collect body nodes for scanning */
    int n_bodies = 0;
    Node** body_nodes = vm_collect_body_nodes(node, 2, &n_bodies);

    Node* bindings = node->children[1];
    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            const char* vname = b->children[0]->symbol;
            int box = needs_local_boxing(body_nodes, n_bodies, vname);
            compile_expr(c, b->children[1], 0);
            if (vm_is_definition_form(b->children[1]))
                chunk_emit(c, OP_VOID, 0);
            if (box) {
                /* Wrap value in a 1-element vector (box) */
                chunk_emit(c, OP_VEC_CREATE, 1);
            }
            int slot = add_local(c, vname);
            if (box) {
                /* Mark this local as boxed */
                c->locals[c->n_locals - 1].boxed = 1;
            }
        }
    }
    /* A tail transfer performs the local cleanup while reusing this frame. */
    vm_compile_scope_body(c, node, 2, saved_locals, tail);
    free(body_nodes);
    c->scope_depth--;
    return;
}

/** @brief Compile `(let* ((var val)...) body...)`: unlike compile_form_let(),
 *         each binding's value expression is compiled with the
 *         previously-bound locals already in scope (sequential, not
 *         parallel, binding).
 *
 *         Mutable-capture boxing (the SW-25 family) applies here exactly as
 *         it does to plain `let`, with one difference forced by sequential
 *         binding: a `let*` binding is in scope for every LATER initializer
 *         as well as for the body, so a nested lambda in a later initializer
 *         captures it too. The scan therefore covers the remaining
 *         initializers together with the body. */
static void compile_form_let_star(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    int saved_locals = c->n_locals;
    c->scope_depth++;
    Node* bindings = node->children[1];
    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            const char* vname = b->children[0]->symbol;
            int n_scope = bindings->n_children - i - 1 + node->n_children - 2;
            Node** scope_nodes = (Node**)malloc((size_t)n_scope * sizeof(*scope_nodes));
            int scope_i = 0;
            for (int j = i + 1; j < bindings->n_children; j++)
                scope_nodes[scope_i++] = bindings->children[j];
            for (int j = 2; j < node->n_children; j++)
                scope_nodes[scope_i++] = node->children[j];
            int box = needs_local_boxing(scope_nodes, n_scope, vname);
            free(scope_nodes);
            compile_expr(c, b->children[1], 0);
            if (vm_is_definition_form(b->children[1]))
                chunk_emit(c, OP_VOID, 0);
            if (box) chunk_emit(c, OP_VEC_CREATE, 1);
            add_local(c, vname);
            if (box) c->locals[c->n_locals - 1].boxed = 1;
        }
    }
    vm_compile_scope_body(c, node, 2, saved_locals, tail);
    c->scope_depth--;
    return;
}

/* Active "letrec is-local-upvalue" slot range: while compiling the
 * initializers of a letrec's bindings, [g_letrec_open_base,
 * g_letrec_open_base + g_letrec_open_count) names the run of local stack
 * slots that hold THIS letrec's own bindings, and g_letrec_current_slot is
 * the specific slot the initializer being compiled RIGHT NOW will bind to.
 * compile_form_lambda() and compile_form_lambda_2() consult this state right
 * after emitting a nested closure: any of ITS OWN upvalues whose
 * enclosing_slot falls in the range is a reference to a sibling letrec
 * binding that may not have been initialized yet when the closure captured
 * it by value, and gets queued for re-snapshotting once every sibling's real
 * value is in place — see compile_patch_letrec_upvalues() and NATIVE_CALL 131
 * in vm_native.c. g_letrec_open_count <= 0 means "no letrec is currently
 * elaborating its initializers" — the common case, and the only case for
 * every ordinary (non-letrec) nested lambda, which must keep its plain
 * by-value capture.
 *
 * The queue can't be drained (emitted as bytecode) at the point a match is
 * found: the closure being patched may be mid-construction and not yet
 * stored anywhere a later GET_LOCAL could re-fetch it from (self-reference —
 * a single-binding recursive letrec — is exactly this case: the closure
 * captures itself before its own SET_LOCAL has run). So each match is
 * recorded as (func_slot, upvalue_index, enclosing_slot) and compile_form_
 * letrec()/letrec_star() emit the actual GET_LOCAL/NATIVE_CALL sequence once
 * per queued entry only after EVERY binding's initializer has been stored,
 * re-fetching the closure fresh by its own final slot.
 *
 * A single active range/slot/queue-window (rather than a stack) suffices:
 * nested letrecs save and restore all of this around their own
 * initializer-compilation window the same way c->scope_depth is threaded, so
 * an inner letrec's state is only ever visible while its own initializers
 * compile. */
static const FuncChunk* g_letrec_open_chunk = NULL;
static int g_letrec_open_base = 0;
static int g_letrec_open_count = 0;
static int g_letrec_current_slot = 0;
#define LETREC_PATCH_CAPACITY 256
static int g_letrec_patch_func_slot[LETREC_PATCH_CAPACITY];
static int g_letrec_patch_uv_index[LETREC_PATCH_CAPACITY];
static int g_letrec_patch_enc_slot[LETREC_PATCH_CAPACITY];
static int g_letrec_patch_n = 0;

/** @brief Queue a (func_slot, upvalue_index, enclosing_slot) triple for
 *         later emission by compile_form_letrec()/compile_form_letrec_star().
 *         Overflow REFUSES the compile rather than dropping the entry: a
 *         dropped patch is a silently miscompiled mutual recursion, exactly
 *         the failure this fix exists to end, and it would reappear only in
 *         the largest letrec forms where it is hardest to spot. */
static void queue_letrec_patch(int func_slot, int uv_index, int enc_slot) {
    if (g_letrec_patch_n >= LETREC_PATCH_CAPACITY) {
        vm_compile_error("letrec upvalue patch queue overflow: too many "
                         "mutually-recursive captures in one letrec form",
                         NULL);
        return;
    }
    g_letrec_patch_func_slot[g_letrec_patch_n] = func_slot;
    g_letrec_patch_uv_index[g_letrec_patch_n] = uv_index;
    g_letrec_patch_enc_slot[g_letrec_patch_n] = enc_slot;
    g_letrec_patch_n++;
}

/** @brief Emit the GET_LOCAL/NATIVE_CALL-131 sequence for every queued patch
 *         in [from, g_letrec_patch_n), then truncate the queue back to
 *         @p from. Called once by compile_form_letrec()/letrec_star() after
 *         all of a letrec's own initializers have been stored, with @p from
 *         the queue depth observed on entry (so a nested letrec's own
 *         entries — already drained before it returned — never resurface
 *         here, and entries pushed by an ENCLOSING letrec that hasn't drained
 *         yet are left untouched). */
static void drain_letrec_patches(FuncChunk* c, int from) {
    for (int i = from; i < g_letrec_patch_n; i++) {
        chunk_emit(c, OP_GET_LOCAL, g_letrec_patch_func_slot[i]);
        chunk_emit(c, OP_DUP, 0);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(g_letrec_patch_uv_index[i])));
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(g_letrec_patch_enc_slot[i])));
        chunk_emit(c, OP_NATIVE_CALL, 131);
        chunk_emit(c, OP_POP, 0);
        chunk_emit(c, OP_POP, 0);
    }
    g_letrec_patch_n = from;
}

/**
 * @brief Compile `(letrec ((var val)...) body...)`: pushes NIL
 *        placeholders and registers all binding names as locals first (so
 *        mutually-recursive references resolve), then compiles each
 *        initializer (SET_LOCAL, or a VEC_SET for a `set!`-boxed binding)
 *        with g_letrec_open_count active over this letrec's own slot range.
 *        A nested lambda initializer that captures a sibling binding by
 *        value before that sibling is assigned gets that one upvalue
 *        re-snapshotted from the sibling's now-final slot value — see
 *        g_letrec_open_base/g_letrec_open_count and NATIVE_CALL 131 in
 *        vm_native.c — so its GET_UPVALUE reads see the other letrec
 *        bindings' final values rather than the placeholder NILs captured at
 *        closure-creation time.
 */
static void compile_form_letrec(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    int saved_locals = c->n_locals;
    c->scope_depth++;
    Node* bindings = node->children[1];
    int n_bindings = 0;

    /* Scope of every letrec binding: all initializers plus the body (the
     * bindings are mutually visible). Used for the SW-25-family mutable
     * capture scan below. */
    int n_scope = bindings->n_children + node->n_children - 2;
    Node** scope_nodes = (Node**)malloc((size_t)n_scope * sizeof(*scope_nodes));
    int scope_i = 0;
    for (int i = 0; i < bindings->n_children; i++) scope_nodes[scope_i++] = bindings->children[i];
    for (int i = 2; i < node->n_children; i++) scope_nodes[scope_i++] = node->children[i];

    /* 1. Push placeholders and register names. A binding that is both
     * `set!`-mutated and captured by a nested lambda gets its heap box HERE,
     * before any initializer runs, so every closure created by an initializer
     * or by the body captures the SAME box (the box pointer is already final
     * at capture time; only its contents change). Without the box such a
     * binding was captured by value and an inner `set!` mutated a private
     * copy — the same defect SW-25 records for parameters. */
    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            int box = needs_boxing(scope_nodes, n_scope, b->children[0]->symbol);
            chunk_emit(c, OP_NIL, 0);
            if (box) chunk_emit(c, OP_VEC_CREATE, 1);
            add_local(c, b->children[0]->symbol);
            if (box) c->locals[c->n_locals - 1].boxed = 1;
            n_bindings++;
        }
    }
    free(scope_nodes);

    /* 2. Compile each initializer and store it: a plain SET_LOCAL for an
     * ordinary binding, a VEC_SET into the box for a boxed one. Active over
     * this whole loop: g_letrec_open_base/count name this letrec's own slot
     * range and g_letrec_current_slot follows whichever binding is being
     * compiled, so a lambda initializer that captures a not-yet-initialized
     * sibling binding gets that upvalue QUEUED for correction (see
     * compile_form_lambda()/compile_form_lambda_2() and
     * compile_patch_letrec_upvalues()) instead of keeping the placeholder NIL
     * it captured by value at closure-creation time. The queue is drained —
     * emitted as actual GET_LOCAL/NATIVE_CALL bytecode — only once every
     * binding below has been stored to its final slot (drain_letrec_patches()),
     * because a self-referencing binding's own patch is not safe to apply
     * until ITS OWN store below has run. */
    const FuncChunk* saved_open_chunk = g_letrec_open_chunk;
    int saved_open_base = g_letrec_open_base, saved_open_count = g_letrec_open_count;
    int saved_current_slot = g_letrec_current_slot;
    int patch_queue_mark = g_letrec_patch_n;
    g_letrec_open_chunk = c;
    g_letrec_open_base = saved_locals;
    g_letrec_open_count = n_bindings;
    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            int slot = resolve_local(c, b->children[0]->symbol);
            int boxed = 0;
            for (int li = c->n_locals - 1; li >= 0; li--)
                if (c->locals[li].slot == slot && c->locals[li].boxed) { boxed = 1; break; }
            g_letrec_current_slot = slot;
            if (slot >= 0 && boxed) {
                int operand_base = c->n_locals; /* box and index are live */
                chunk_emit(c, OP_GET_LOCAL, slot);                      /* box    */
                add_operand_local(c);
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));/* index  */
                add_operand_local(c);
                compile_expr(c, b->children[1], 0);                     /* value  */
                if (vm_is_definition_form(b->children[1]))
                    chunk_emit(c, OP_VOID, 0);
                c->n_locals = operand_base;
                chunk_emit(c, OP_VEC_SET, 0);
                chunk_emit(c, OP_POP, 0);   /* VEC_SET pushes NIL; discard it */
            } else {
                compile_expr(c, b->children[1], 0);
                if (vm_is_definition_form(b->children[1]))
                    chunk_emit(c, OP_VOID, 0);
                if (slot >= 0) chunk_emit(c, OP_SET_LOCAL, slot);
            }
        }
    }
    drain_letrec_patches(c, patch_queue_mark);
    g_letrec_open_chunk = saved_open_chunk;
    g_letrec_open_base = saved_open_base;
    g_letrec_open_count = saved_open_count;
    g_letrec_current_slot = saved_current_slot;

    /* OP_TAIL_CALL_POPN combines frame reuse with cleanup of these bindings. */
    vm_compile_scope_body(c, node, 2, saved_locals, tail);
    c->scope_depth--;
    return;
}

/** @brief Compile `(letrec* ((var val)...) body...)`: like
 *         compile_form_letrec() (NIL placeholders + SET_LOCAL
 *         initializers), including the same open-upvalue patching step.
 *         letrec*'s sequential initialization does not remove the need for
 *         it: R7RS lets a `letrec*` initializer's lambda name a binding
 *         declared LATER as long as it is not CALLED before that binding is
 *         initialized, so a forward-referencing closure still captures the
 *         placeholder by value at closure-creation time and still has to be
 *         re-snapshotted once every binding holds its final value. Without
 *         the patch the VM called the NIL placeholder and died on a fatal
 *         runtime error where the native engine returned the right answer.
 *         Mutable-capture boxing applies identically (SW-25 family). */
static void compile_form_letrec_star(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    int saved_locals = c->n_locals;
    c->scope_depth++;
    Node* bindings = node->children[1];

    int n_scope = bindings->n_children + node->n_children - 2;
    Node** scope_nodes = (Node**)malloc((size_t)n_scope * sizeof(*scope_nodes));
    int scope_i = 0;
    for (int i = 0; i < bindings->n_children; i++) scope_nodes[scope_i++] = bindings->children[i];
    for (int i = 2; i < node->n_children; i++) scope_nodes[scope_i++] = node->children[i];

    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            int box = needs_boxing(scope_nodes, n_scope, b->children[0]->symbol);
            chunk_emit(c, OP_NIL, 0);
            if (box) chunk_emit(c, OP_VEC_CREATE, 1);
            add_local(c, b->children[0]->symbol);
            if (box) c->locals[c->n_locals - 1].boxed = 1;
        }
    }
    free(scope_nodes);
    int n_let_locals = c->n_locals - saved_locals;
    /* Same open-slot range and patch queue as compile_form_letrec(): a
     * forward reference from one initializer's lambda to a sibling declared
     * later captures that sibling's placeholder by value, and is corrected
     * only after every binding below has been stored. */
    const FuncChunk* saved_open_chunk = g_letrec_open_chunk;
    int saved_open_base = g_letrec_open_base, saved_open_count = g_letrec_open_count;
    int saved_current_slot = g_letrec_current_slot;
    int patch_queue_mark = g_letrec_patch_n;
    g_letrec_open_chunk = c;
    g_letrec_open_base = saved_locals;
    g_letrec_open_count = n_let_locals;
    for (int i = 0; i < bindings->n_children; i++) {
        Node* b = bindings->children[i];
        if (b->type == N_LIST && b->n_children == 2 && b->children[0]->type == N_SYMBOL) {
            int slot = resolve_local(c, b->children[0]->symbol);
            int boxed = 0;
            for (int li = c->n_locals - 1; li >= 0; li--)
                if (c->locals[li].slot == slot && c->locals[li].boxed) { boxed = 1; break; }
            g_letrec_current_slot = slot;
            if (slot >= 0 && boxed) {
                int operand_base = c->n_locals; /* box and index are live */
                chunk_emit(c, OP_GET_LOCAL, slot);
                add_operand_local(c);
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
                add_operand_local(c);
                compile_expr(c, b->children[1], 0);
                if (vm_is_definition_form(b->children[1]))
                    chunk_emit(c, OP_VOID, 0);
                c->n_locals = operand_base;
                chunk_emit(c, OP_VEC_SET, 0);
                chunk_emit(c, OP_POP, 0);
            } else {
                compile_expr(c, b->children[1], 0);
                if (vm_is_definition_form(b->children[1]))
                    chunk_emit(c, OP_VOID, 0);
                if (slot >= 0) chunk_emit(c, OP_SET_LOCAL, slot);
            }
        }
    }
    drain_letrec_patches(c, patch_queue_mark);
    g_letrec_open_chunk = saved_open_chunk;
    g_letrec_open_base = saved_open_base;
    g_letrec_open_count = saved_open_count;
    g_letrec_current_slot = saved_current_slot;
    vm_compile_scope_body(c, node, 2, saved_locals, tail);
    c->scope_depth--;
    return;
}

/**
 * @brief Compile a top-level or internal `(define name value)` or
 *        `(define (name params... [. rest]) body...)` form. The simple
 *        variable case just compiles the value and binds it as a new
 *        local. The function case reserves the function's local slot
 *        first (so recursive calls can capture it as an upvalue),
 *        compiles the body into a separate FuncChunk (handling a dotted
 *        rest parameter via OP_PACK_REST), then inlines that chunk's code
 *        into @p c and emits an OP_CLOSURE over it.
 */
/** @brief Resolve a formal-parameter node to its bound name, tolerating a
 *         type-annotated `(name : type)` list form (the name is its first
 *         child); a bare symbol is returned verbatim, anything else as "". */
static const char* param_name(Node* p) {
    if (!p) return "";
    if (p->type == N_SYMBOL) return p->symbol;
    if (p->type == N_LIST && p->n_children >= 1 && p->children[0]->type == N_SYMBOL)
        return p->children[0]->symbol;
    return "";
}

/**
 * @brief Heap-box every parameter of the just-opened function chunk @p func
 *        that is `set!`-mutated (SW-25, SW-62).
 *
 * THE DEFECT THIS CLOSES. `compile_form_let()` has always run needs_boxing()
 * over its bindings, so a `let`-bound variable that an inner lambda mutates
 * lives in a shared 1-element vector and every closure sees the same cell.
 * PARAMETERS never got that treatment: compile_form_define(),
 * compile_form_lambda() and compile_form_lambda_2() called add_local() for
 * each parameter and went straight to the body. A parameter was therefore
 * captured BY VALUE — OP_CLOSURE copies the enclosing slot into the closure's
 * upvalue array — so `(define (f n) ((lambda () (set! n (+ n 1)))) n)` mutated
 * the closure's private copy and answered 5 where native answers 6, with no
 * diagnostic.
 *
 * The open-slot relay (native calls 151/252) is NOT an alternative here: it
 * aliases an absolute VM stack slot and is deliberately restricted to the
 * top-level chunk, because a function's frame is destroyed on return and the
 * alias would outlive it (see compile_form_lambda_2()). Boxing is the
 * mechanism that works at every depth, and is what native's mutable-capture
 * lowering does.
 *
 * WHY THE WRAP IS EMITTED, NOT THE BINDING REWRITTEN. A `let` boxes at the
 * binding site because it computes the value itself; a parameter's value is
 * placed in the frame by the CALLER, so the box has to be installed at
 * function entry instead: read the incoming argument, wrap it in a 1-element
 * vector, store it back into the same slot. Every later read/write of that
 * name compiles through the boxed paths in compile_expr()/compile_form_set()
 * because the Local is marked `boxed`, and a nested closure capturing it
 * copies the BOX pointer — which is exactly the sharing that was missing.
 *
 * MUST BE CALLED after all parameters (including a rest parameter and its
 * OP_PACK_REST) are in place and before any body expression is compiled:
 * OP_PACK_REST reads the raw argument window `sp - fp`, which the wrap would
 * otherwise disturb.
 *
 * @param func       The callee chunk whose locals are exactly its parameters.
 * @param body_nodes The function's body expressions.
 * @param n_bodies   Number of entries in @p body_nodes.
 */
static void vm_box_mutable_captured_params(FuncChunk* func, Node* body_nodes[],
                                           int n_bodies) {
    if (n_bodies <= 0) return;
    for (int li = 0; li < func->n_locals; li++) {
        if (func->locals[li].boxed || !func->locals[li].name) continue;
        if (!needs_parameter_boxing(body_nodes, n_bodies,
                                    func->locals[li].name)) continue;
        int slot = func->locals[li].slot;
        chunk_emit(func, OP_GET_LOCAL, slot);   /* push the incoming argument */
        chunk_emit(func, OP_VEC_CREATE, 1);     /* wrap it in a 1-element box */
        chunk_emit(func, OP_SET_LOCAL, slot);   /* store the box back (pops)   */
        func->locals[li].boxed = 1;
    }
}

/**
 * @brief Collect the body expressions of a function form into @p out for the
 *        capture/mutation scan, returning how many were collected.
 */
static Node** vm_collect_body_nodes(Node* node, int body_start, int* out_n) {
    int n = node && body_start < node->n_children ? node->n_children - body_start : 0;
    Node** out = n ? (Node**)malloc((size_t)n * sizeof(*out)) : NULL;
    for (int i = 0; i < n; i++) out[i] = node->children[body_start + i];
    if (out_n) *out_n = n;
    return out;
}

/* The name a top-level binding carries while its initializer runs: the
 * syntax color mark alone, which no reader produces as a symbol, so nothing
 * resolves to the slot until the definition binds it. */
#define VM_TOPLEVEL_PENDING_BINDING "\x1d"

static void compile_form_define(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    /* A top-level definition a template introduced defines the uncolored
     * name (ADR-0026), as definitions from templates always did. */
    if (c->enclosing == NULL && c->scope_depth == 0) {
        Node* name = node->children[1]->type == N_LIST && node->children[1]->n_children > 0
            ? node->children[1]->children[0] : node->children[1];
        if (name->type == N_SYMBOL)
            name->symbol[eshkol_syntax_base_length(name->symbol)] = '\0';
    }
    if (node->children[1]->type == N_SYMBOL) {
        /* Simple variable definition */
        int redef_slot = vm_redefinition_target_slot(c, node->children[1]->symbol);
        if (redef_slot < 0 && (c->enclosing != NULL || c->scope_depth > 0))
            redef_slot = vm_predeclared_definition_slot(c, node->children[1]->symbol);
        if (redef_slot < 0 && g_vm_module_predeclared_depth > 0 &&
            c->enclosing == NULL)
            redef_slot = resolve_local(c, node->children[1]->symbol);
        if (redef_slot >= 0 && vm_local_slot_is_boxed(c, redef_slot)) {
            /* A captured/mutated top-level variable is represented by one
             * stable vector cell. Redefinition updates that cell so closures
             * holding the original location observe the new value. */
            /* The cell and its index sit on the stack while the initializer
             * runs, so they are tracked as operand locals: a binding form in
             * the initializer (let, let*, named let, do) then allocates its
             * slots above them instead of over them. */
            int operand_base = c->n_locals;
            chunk_emit(c, OP_GET_LOCAL, redef_slot);
            add_operand_local(c);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            add_operand_local(c);
            compile_expr(c, node->children[2], 0);
            c->n_locals = operand_base;
            chunk_emit(c, OP_VEC_SET, 0);
            chunk_emit(c, OP_POP, 0); /* discard VEC_SET's unspecified value */
            /* Internal definitions keep their predeclared slot as a local.
             * Only a top-level redefinition also provides a top-level result. */
            if (c->enclosing == NULL && c->scope_depth == 0)
                chunk_emit(c, OP_NIL, 0);
            return;
        }
        if (redef_slot < 0 && c->enclosing == NULL && c->scope_depth == 0) {
            /* A new top-level binding. Its operand-stack slot is reserved
             * BEFORE the initializer runs, under a name no identifier can
             * spell, so the initializer cannot see it; the name is bound once
             * the value is stored. The slot therefore sits below the stack
             * top of any continuation the initializer captures, so the image
             * carries it as the definition's own control slot. Re-entering
             * `(define r (call/cc ...))` stores the delivered value there,
             * and the commit that follows assigns the binding -- R7RS 5.3.1:
             * a second definition assigns the same location
             * (vm_exec_global_mark). */
            chunk_emit(c, OP_NIL, 0);
            int slot = add_local(c, VM_TOPLEVEL_PENDING_BINDING);
            compile_expr(c, node->children[2], 0);
            chunk_emit(c, OP_SET_LOCAL, slot);
            if (slot >= 0) {
                free(c->locals[slot].name);
                c->locals[slot].name = strdup(node->children[1]->symbol);
                c->locals[slot].serial = ++g_vm_binding_serial;
            }
            return;
        }
        compile_expr(c, node->children[2], 0);
        if (redef_slot >= 0) {
            /* R7RS §5.3.1: assign to the name's existing location, so every
             * closure that already captured that slot sees the new value.
             * SET_LOCAL consumes the value; push NIL in its place so the
             * caller's "this define added no local, POP its result"
             * bookkeeping still balances. */
            chunk_emit(c, OP_SET_LOCAL, redef_slot);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
        /* A variable define inside a lexical scope is a mutable location from
         * the point of view of every later form in that scope.  The enclosing
         * body prepass supplies the exact set for let/let-values bindings;
         * plain internal variable defines are conservatively boxed here so a
         * compiler-generated guard handler can never capture a private value.
         * The shared policy is deliberately used for this conservative case. */
        const int local_definition = c->enclosing != NULL || c->scope_depth > 0;
        const int box = local_definition &&
            eshkol_mutation_may_be_observed_after_mutation(1, 1, 0);
        if (box) chunk_emit(c, OP_VEC_CREATE, 1);
        add_local(c, node->children[1]->symbol);
        if (box) c->locals[c->n_locals - 1].boxed = 1;
        return;
    }
    if (node->children[1]->type == N_LIST && node->children[1]->n_children >= 1) {
        /* Function definition: (define (name params...) [: rettype] body) */
        Node* sig = node->children[1];
        char* fname = sig->children[0]->symbol;

        /* R7RS §5.3.1: a redefinition reuses the name's existing location
         * rather than binding a new one, so the body below also resolves the
         * name to that slot. */
        const int root_definition = c->enclosing == NULL && c->scope_depth == 0;
        int redef_slot = root_definition ? vm_redefinition_target_slot(c, fname) : -1;
        if (redef_slot < 0 && g_vm_module_predeclared_depth > 0 &&
            root_definition)
            redef_slot = resolve_local(c, fname);
        int forward_slot = root_definition ? vm_forward_function_slot(c, fname) : -1;
        int predeclared_local = !root_definition
            ? vm_predeclared_definition_slot(c, fname) : -1;
        /* A lexical shorthand definition is a mutable binding location, just
         * like a local variable definition.  Establish its box before
         * compiling the procedure body so self and sibling closures capture
         * the cell rather than a snapshot of the current NIL slot.  Root
         * definitions keep their long-standing open-slot/repatch behavior. */
        const int local_function_cell = !root_definition;
        int func_slot;
        if (local_function_cell && redef_slot < 0 && forward_slot < 0 &&
            predeclared_local < 0) {
            chunk_emit(c, OP_NIL, 0);
            chunk_emit(c, OP_VEC_CREATE, 1);
            func_slot = add_local(c, fname);
            vm_mark_local_slot_boxed(c, func_slot);
        } else if (predeclared_local >= 0) {
            func_slot = predeclared_local;
        } else {
            func_slot = redef_slot >= 0 ? redef_slot :
                        (forward_slot >= 0 ? forward_slot : add_local(c, fname));
        }
        int stores_existing_slot = (redef_slot >= 0 || forward_slot >= 0) &&
                                   predeclared_local < 0;

        /* Compile function body into a separate chunk.
         * The body can reference fname via GET_UPVALUE which will be captured
         * from the enclosing scope's func_slot. */
        FuncChunk func; chunk_init_arrays(&func);
        func.enclosing = c;
        func.function_name = fname;

        /* Check for dot notation in params: (name x y . rest). A bare `.`
         * marks the variadic tail; the R7RS 7.1.1 vertical-line spelling
         * `|.|` is an ordinary parameter NAMED "." and must not trigger
         * this (is_verbatim), matching every other dot-delimiter site. */
        int has_rest = 0, fixed_params = sig->n_children - 1;
        for (int i = 1; i < sig->n_children; i++) {
            if (sig->children[i]->type == N_SYMBOL && !sig->children[i]->is_verbatim &&
                eshkol_syntax_base_is(sig->children[i]->symbol, ".")) {
                has_rest = 1;
                fixed_params = i - 1;
                break;
            }
        }
        if (!vm_check_declared_arity(fixed_params, fname)) {
            chunk_free_arrays(&func);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
        func.param_count = has_rest ? VM_FUNC_ARITY_VARIADIC : fixed_params;

        /* Add fixed parameters as locals.  Each parameter may be a bare symbol
         * or a type-annotated (name : type) list — bind the name in both. */
        for (int i = 1; i <= fixed_params; i++)
            add_local(&func, param_name(sig->children[i]));
        /* Add rest parameter if present */
        if (has_rest && fixed_params + 2 < sig->n_children) {
            add_local(&func, param_name(sig->children[fixed_params + 2])); /* name after dot */
            chunk_emit(&func, OP_PACK_REST, fixed_params);
        }

        /* Skip a `: rettype` return-type annotation between the signature and
         * the body (e.g. (define (f x) : real (+ x 1))). */
        int body_start = 2;
        if (node->n_children >= 4 && node->children[2]->type == N_SYMBOL
            && eshkol_syntax_base_is(node->children[2]->symbol, ":"))
            body_start = 4;

        /* SW-25: a parameter that is `set!`-mutated AND captured by a nested
         * lambda must be shared through a heap box, exactly as a `let` binding
         * is; otherwise the closure mutates a private copy. */
        {
            int n_bodies = 0;
            Node** body_nodes = vm_collect_body_nodes(node, body_start, &n_bodies);
            vm_box_mutable_captured_params(&func, body_nodes, n_bodies);
            free(body_nodes);
        }

        /* Compile the procedure body as one lexical scope.  The prepass
         * reserves all internal definitions, including later mutual siblings. */
        vm_compile_scope_body(&func, node, body_start, func.n_locals, 1);
        chunk_emit(&func, OP_RETURN, 0);

        /* Emit function code at end of current chunk, record its PC */
        int func_pc = c->code_len + 2; /* +2 for CLOSURE + NOP below */
        /* Map child constants to parent indices */
        int* const_map = vm_alloc_const_map(func.n_constants);
        if (!const_map) {
            vm_compile_error("unable to allocate closure constant map", NULL);
            chunk_free_arrays(&func);
            return;
        }
        for (int i = 0; i < func.n_constants; i++) {
            const_map[i] = chunk_add_const(c, func.constants[i]);
        }
        int cfunc = chunk_add_const(c, INT_VAL(0)); /* placeholder for func PC */

        int jover = placeholder(c);
        int actual_func_pc = c->code_len;
        c->constants[cfunc].as.i = VM_PACK_FUNC_ARITY(actual_func_pc, func.param_count);

        /* Adjust nested function PC constants: any constant in the child
         * that was used as a CLOSURE operand contains a PC relative to the
         * child chunk. After inlining, it needs to be offset by actual_func_pc. */
        for (int i = 0; i < func.code_len; i++) {
            if (func.code[i].op == OP_CLOSURE || func.code[i].op == OP_CLOSURE_LONG) {
                int ci = vm_closure_const_index(func.code[i]);
                int parent_ci = const_map[ci];
                /* The constant holds a PC relative to child chunk start.
                 * Adjust to be relative to parent chunk start. */
                c->constants[parent_ci].as.i += actual_func_pc;
            }
        }

        /* Copy function body with proper remapping */
        for (int i = 0; i < func.code_len; i++) {
            Instr fi = func.code[i];
            if (fi.op == OP_CONST) fi.operand = const_map[fi.operand];
            if (fi.op == OP_JUMP || fi.op == OP_JUMP_IF_FALSE || fi.op == OP_LOOP || fi.op == OP_PUSH_HANDLER)
                fi.operand += actual_func_pc;
            if (fi.op == OP_CLOSURE || fi.op == OP_CLOSURE_LONG)
                vm_remap_closure_constant(&fi, const_map);
            chunk_emit_instr(c, fi);
        }
        if (c->enclosing == NULL && func.n_upvalues == 0 && strcmp(fname, "main") != 0) {
            chunk_add_entry(c, fname, func.param_count, func.n_locals,
                            func.n_upvalues, actual_func_pc, func.code_len);
        }

        /* Patch jump over function body */
        patch(c, jover, OP_JUMP, c->code_len);

        /* Emit CLOSURE instruction for the defined function.
         * For self-recursion: the closure captures itself from func_slot.
         * We push func_slot's value (currently NIL) as upvalue,
         * then create closure, then patch func_slot to point to the closure. */
        /* Emit upvalue captures for CLOSURE.
         * The function body compiled into `func` may reference:
         *   - Its own name (self-reference for recursion) → upvalue index determined by func.upvalues
         *   - Other enclosing locals (fold, etc.) → also in func.upvalues
         * Push each upvalue value from the enclosing scope, then CLOSURE captures them. */
        int n_upvals = func.n_upvalues;
        int self_uv_idx = -1;

        /* Keep box and index below the closure's capture operands.  CLOSURE
         * consumes the captures and leaves the new procedure as VEC_SET's
         * value, so the cell is populated in place without disturbing the
         * local slot that later references resolve through. */
        if (local_function_cell && !stores_existing_slot) {
            chunk_emit(c, OP_GET_LOCAL, func_slot);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
        }

        for (int i = 0; i < n_upvals; i++) {
            if (strcmp(func.upvalues[i].name, fname) == 0) {
                /* Lexical self-reference captures the binding cell; a root
                 * function keeps its historical NIL/self-upvalue patch. */
                if (local_function_cell && !stores_existing_slot)
                    chunk_emit(c, OP_GET_LOCAL, func_slot);
                else
                    chunk_emit(c, OP_NIL, 0);
                self_uv_idx = func.upvalues[i].index;
            } else {
                /* Capture from enclosing scope (local or upvalue) */
                chunk_emit(c, func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                           func.upvalues[i].enclosing_slot);
            }
        }

        chunk_emit_closure(c, cfunc, n_upvals);
        if (self_uv_idx >= 0) {
            if (!local_function_cell || stores_existing_slot)
                chunk_emit(c, OP_CLOSE_UPVALUE, self_uv_idx);  /* root self patch */
        }
        /* Convert local upvalues to open (stack slot references)
         * for top-level defines only (where enclosing scope persists forever). */
        if (!local_function_cell) {
            for (int i = 0; i < n_upvals; i++) {
                if (i == self_uv_idx) continue;
                if (!func.upvalues[i].is_local) continue;
                if (vm_slot_is_iteration_binding(c, func.upvalues[i].enclosing_slot)) continue;
                    chunk_emit(c, OP_DUP, 0);
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
                chunk_emit(c, OP_NATIVE_CALL, 151);
                chunk_emit(c, OP_POP, 0);
                /* Record for group re-patching (mutual recursion) */
                if (g_repatch_func_slots && g_n_repatch < 256) {
                    g_repatch_func_slots[g_n_repatch] = func_slot;
                    g_repatch_uv_indices[g_n_repatch] = i;
                    g_repatch_enc_slots[g_n_repatch] = func.upvalues[i].enclosing_slot;
                    g_n_repatch++;
                }
            }
        }
        if (stores_existing_slot) {
            /* Store into the already-reserved location. For a redefinition
             * this is R7RS §5.3.1; for a forward procedure slot it makes all
             * closures that captured the slot observe the definition when its
             * source position is reached. */
            chunk_emit(c, OP_SET_LOCAL, func_slot);
            chunk_emit(c, OP_NIL, 0);
        } else if (local_function_cell) {
            /* The closure's self and sibling captures already point at the
             * cell; initialize its element while keeping the cell as the
             * lexical local's sole stack value. */
            chunk_emit(c, OP_VEC_SET, 0);
            chunk_emit(c, OP_POP, 0);
        } else if (c->enclosing != NULL) {
            /* Nested defines own a real local slot in their enclosing
             * activation. Keep one copy on the operand stack as the live local
             * and duplicate it into the slot explicitly; enclosing sequence
             * code recognizes definitions and does not discard that copy. */
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_SET_LOCAL, func_slot);
        }
        free(const_map);
        chunk_free_arrays(&func);
        return;
    }
}

/**
 * @brief Compile `(set! name value)`: for an unboxed local, a direct
 *        OP_SET_LOCAL; for an assignment-converted local (see
 *        needs_boxing()), a VEC_SET into its 1-element box vector. When
 *        @p name isn't a local in the current scope, walks the enclosing
 *        FuncChunk chain to find it, threading upvalue registrations
 *        through every intermediate scope (mirroring how a read reference
 *        would resolve it) and emitting OP_SET_UPVALUE or a boxed VEC_SET
 *        through the upvalue. Fails compilation if the name can't be resolved.
 *        Always pushes NIL as the (unspecified) result.
 */
static void compile_form_set_bang(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    vm_resolve_colored_identifier(c, node->children[1]);
    const Node* identifier = node->children[1];
    int slot = resolve_macro_local(c, identifier);

    /* Check if the target variable is boxed */
    int is_boxed = 0;
    if (slot >= 0) {
        for (int li = c->n_locals - 1; li >= 0; li--) {
            if (c->locals[li].slot == slot && c->locals[li].boxed) { is_boxed = 1; break; }
        }
    }

    if (slot >= 0 && is_boxed) {
        /* Boxed local: emit GET_LOCAL(box), CONST(0), compile(value), VEC_SET.
         *
         * OP_VEC_SET pops its three operands and PUSHES NIL, but the shared
         * tail below already pushes the NIL that `set!` evaluates to. Without
         * this POP the boxed paths left TWO values where every caller pops
         * one, so each execution stranded one operand-stack value. Inside a
         * frame that is about to RETURN the surplus was absorbed and invisible;
         * in a bytecode loop compiled into the SAME chunk — a `do` body, whose
         * statements are followed by exactly one OP_POP each — it accumulated
         * once per iteration until the operand stack overflowed. */
        int saved_locals = c->n_locals;
        chunk_emit(c, OP_GET_LOCAL, slot);  /* push box (vector) */
        add_operand_local(c);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0))); /* index 0 */
        add_operand_local(c);
        compile_expr(c, node->children[2], 0); /* compile new value */
        chunk_emit(c, OP_VEC_SET, 0);       /* box[0] = value */
        chunk_emit(c, OP_POP, 0);           /* discard VEC_SET's NIL */
        c->n_locals = saved_locals;
    } else if (slot >= 0) {
        /* Unboxed local: direct SET_LOCAL */
        compile_expr(c, node->children[2], 0);
        chunk_emit(c, OP_SET_LOCAL, slot);
    } else {
        /* Try upvalue resolution for outer-scope mutation */
        char capture_key[192];
        const char* name = vm_macro_capture_name(identifier, capture_key,
                                                 sizeof(capture_key));
        /* Every enclosing chunk is searched, however deep the nesting. */
        VmChunkChain chain;
        int depth = vm_chunk_chain_open(&chain, c);
        int found = 0;
        /* Nearest enclosing scope first — see the read path's note. Walking
         * outermost-first made `set!` on a shadowed name assign the TOP-LEVEL
         * binding rather than the nearer one the reference reads. */
        for (int d = 1; d < depth && !found; d++) {
            int enc_slot = resolve_macro_local(chain.items[d], identifier);
            if (enc_slot >= 0) {
                /* Check if the source variable is boxed */
                int var_boxed = 0;
                for (int li = chain.items[d]->n_locals - 1; li >= 0; li--) {
                    if (chain.items[d]->locals[li].slot == enc_slot && chain.items[d]->locals[li].boxed) {
                        var_boxed = 1; break;
                    }
                }

                int prev_slot = enc_slot;
                int prev_is_local = 1;
                for (int level = d - 1; level >= 0; level--) {
                    FuncChunk* fc = chain.items[level];
                    int uv_idx = -1;
                    for (int i = 0; i < fc->n_upvalues; i++) {
                        if (strcmp(fc->upvalues[i].name, name) == 0) {
                            uv_idx = fc->upvalues[i].index; break;
                        }
                    }
                    if (uv_idx < 0 && chunk_ensure_upvalue_cap(fc, fc->n_upvalues + 1)) {
                        uv_idx = fc->n_upvalues;
                        fc->upvalues[fc->n_upvalues].name = strdup(name);
                        fc->upvalues[fc->n_upvalues].enclosing_slot = prev_slot;
                        fc->upvalues[fc->n_upvalues].index = uv_idx;
                        fc->upvalues[fc->n_upvalues].is_local = prev_is_local;
                        fc->upvalues[fc->n_upvalues].boxed = var_boxed;
                        fc->n_upvalues++;
                    } else if (uv_idx < 0) {
                        vm_compile_error("unable to allocate closure capture storage",
                                         "the compiler could not grow the free-variable table");
                    }
                    prev_slot = uv_idx;
                    prev_is_local = 0;
                }
                int final_uv = -1;
                for (int i = 0; i < c->n_upvalues; i++) {
                    if (strcmp(c->upvalues[i].name, name) == 0) {
                        final_uv = c->upvalues[i].index; break;
                    }
                }
                if (final_uv >= 0) {
                    if (var_boxed) {
                        /* Boxed upvalue: GET_UPVALUE(box), CONST 0, value,
                         * VEC_SET — then discard VEC_SET's NIL, for the same
                         * reason as the boxed-local path above. */
                        int saved_locals = c->n_locals;
                        chunk_emit(c, OP_GET_UPVALUE, final_uv);
                        add_operand_local(c);
                        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
                        add_operand_local(c);
                        compile_expr(c, node->children[2], 0);
                        chunk_emit(c, OP_VEC_SET, 0);
                        chunk_emit(c, OP_POP, 0);
                        c->n_locals = saved_locals;
                    } else {
                        compile_expr(c, node->children[2], 0);
                        chunk_emit(c, OP_SET_UPVALUE, final_uv);
                    }
                    found = 1;
                }
            }
        }
        vm_chunk_chain_close(&chain);
        if (!found) {
            char detail[256];
            snprintf(detail, sizeof(detail), "set! target '%s' is not defined", name);
            vm_compile_error("set! on undefined variable", detail);
        }
    }
    /* set! returns void — push NIL */
    chunk_emit(c, OP_VOID, 0);  /* ADR-0024: set! evaluates to the unspecified value */
    return;
}

/**
 * @brief Compile `(do ((var init [step])...) (test result...) body...)`.
 *
 * Emits: bind the loop variables, then loop — evaluate the exit test; if true,
 * evaluate the result expressions (last one in tail position when the scope
 * needs no cleanup) and leave the loop; if false, run the body, evaluate ALL
 * step expressions before storing any of them (so each step sees the pre-step
 * values of the others — R7RS 4.2.4 parallel update), then loop back.
 *
 * THREE DEFECTS THIS REPLACES.
 *
 *  1. THE LOOP VARIABLES WERE NEVER POPPED (LE-10, and a silent-wrong case
 *     wider than the one that entry was filed for). `compile_form_let()` ends
 *     with `OP_POPN n_let_locals`; this function ended by decrementing
 *     `c->n_locals` — a COMPILE-TIME bookkeeping change with no runtime
 *     effect — so every `do` form stranded one operand-stack value per loop
 *     variable. Top-level bindings live in stack slots the compiler hands out
 *     by counting (`add_local`), and the top-level driver emits exactly one
 *     `OP_POP` per expression that grew no local, so the stranded values shift
 *     every later slot. This is the same corruption documented on
 *     compile_form_require() and compile_form_with_region(), reached a third
 *     way. It needed no closure and no capture to bite:
 *
 *         (do ((i 0 (+ i 1))) ((= i 2)) 1)
 *         (define q 42)
 *         (display q)          ; VM 2, native 42 — q read the stranded `i`
 *
 *     Two sequential `do` loops miscompiled the second one the same way
 *     (VM 13, native 40). The loud shapes LE-10 records — "VM heap object
 *     limit reached", "calling non-function", and hangs — are the same
 *     stranding landing on a slot whose junk happens to be a loop counter or
 *     a callee.
 *
 *  2. THE BODY AND STEPS WERE COMPILED TWICE. The function used to emit a
 *     complete first version of the loop, then "discard" it with
 *     `c->code_len = loop_top` and re-emit — leftover scaffolding from a
 *     debugging session, its reasoning still in the source as commentary about
 *     JUMP_IF_FALSE polarity. Rewinding `code_len` un-emits CODE and nothing
 *     else: the discarded pass had already appended to the constant pool,
 *     registered upvalues, written closure PC constants pointing into the
 *     region about to be overwritten, and pushed entries onto the global
 *     forward-reference repatch arrays. Compiling a body for its side effects
 *     and throwing the code away is not a discard; the correct structure is
 *     simply emitted once below.
 *
 *  3. A MUTATED-AND-CAPTURED LOOP VARIABLE WAS CAPTURED BY VALUE (SW-34).
 *     `compile_form_let()` has always run `needs_boxing()` over its bindings;
 *     this function bound its variables with a bare `add_local()`, so
 *     `OP_CLOSURE` copied the variable's VALUE into the closure's upvalue
 *     array and an inner `set!` mutated a private copy:
 *
 *         (define (f n)
 *           (do ((i 0 (+ i 1)) (a 0)) ((= i n) a)
 *               ((lambda () (set! a (+ a 1))))))
 *         (f 5)                ; VM 0, native 5
 *
 *     The same loop at TOP LEVEL was correct, which is the tell: the top-level
 *     chunk has the open-slot relay (native calls 151/252) aliasing an
 *     absolute VM stack slot, and that relay is deliberately restricted to the
 *     root chunk because a function's frame dies on return. Boxing is the
 *     mechanism that works at every depth — the same fix, and the same
 *     `needs_boxing()` predicate, that the `let` binding form already used.
 *
 * A do variable is in scope for the test, the results, the body AND every step
 * expression, so the capture scan covers all four; a variable captured only by
 * a step or a result is boxed just the same.
 */
static void compile_form_do(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head;
    int saved_locals = c->n_locals;
    c->scope_depth++;
    Node* vars = node->children[1];
    Node* test = node->children[2];

    /* Everything a do variable is in scope for, for needs_boxing(). */
    int n_scope = (test && test->type == N_LIST ? test->n_children : 0) +
        (node->n_children > 3 ? node->n_children - 3 : 0);
    for (int i = 0; i < vars->n_children; i++)
        if (vars->children[i]->type == N_LIST && vars->children[i]->n_children >= 3) n_scope++;
    Node** scope_nodes = (Node**)malloc((size_t)n_scope * sizeof(*scope_nodes));
    int scope_i = 0;
    if (test && test->type == N_LIST)
        for (int i = 0; i < test->n_children; i++)
            scope_nodes[scope_i++] = test->children[i];
    for (int i = 3; i < node->n_children; i++)
        scope_nodes[scope_i++] = node->children[i];
    for (int i = 0; i < vars->n_children; i++) {
        Node* b = vars->children[i];
        if (b->type == N_LIST && b->n_children >= 3) scope_nodes[scope_i++] = b->children[2];
    }
    for (int i = 0; i < vars->n_children; i++) {
        Node* binding = vars->children[i];
        if (binding->type != N_LIST || binding->n_children < 2 ||
            binding->n_children > 3 || binding->children[0]->type != N_SYMBOL) {
            vm_compile_error("do: invalid binding", NULL);
            free(scope_nodes);
            for (int j = saved_locals; j < c->n_locals; j++) {
                free(c->locals[j].name);
                c->locals[j].name = NULL;
            }
            c->n_locals = saved_locals;
            c->scope_depth--;
            return;
        }
        compile_expr(c, binding->children[1], 0);
        add_operand_local(c);
    }
    for (int i = 0; i < vars->n_children; i++) {
        Local* local = &c->locals[saved_locals + i];
        const char* name = vars->children[i]->children[0]->symbol;
        free(local->name);
        local->name = strdup(name);
        local->compiler_temporary = 0;
        local->iteration_binding = 1;
        local->boxed = needs_local_boxing(scope_nodes, n_scope, name);
        if (local->boxed) {
            chunk_emit(c, OP_GET_LOCAL, local->slot);
            chunk_emit(c, OP_VEC_CREATE, 1);
            chunk_emit(c, OP_SET_LOCAL, local->slot);
        }
    }
    free(scope_nodes);
    int n_do_locals = c->n_locals - saved_locals;

    if (test && test->type == N_LIST && test->n_children >= 1) {
        int loop_top = c->code_len;

        /* Exit test. TRUE means leave the loop, so the body is the FALSE arm. */
        compile_expr(c, test->children[0], 0);
        int jbody = placeholder(c);           /* JUMP_IF_FALSE -> body */

        /* The exit sequence shares the loop scope and its tail cleanup. */
        int prior_cleanup = c->tail_cleanup;
        if (test->n_children >= 2) {
            for (int i = 1; i < test->n_children; i++) {
                int is_last = (i == test->n_children - 1);
                c->tail_cleanup = prior_cleanup + c->n_locals - saved_locals;
                compile_expr(c, test->children[i], is_last && tail);
                if (!is_last && !vm_is_definition_form(test->children[i]))
                    chunk_emit(c, OP_POP, 0);
            }
        } else {
            chunk_emit(c, OP_NIL, 0);
        }
        c->tail_cleanup = prior_cleanup;
        int result_locals = c->n_locals - saved_locals - n_do_locals;
        if (result_locals > 0) chunk_emit(c, OP_POPN, result_locals);
        c->n_locals = saved_locals + n_do_locals;
        int jexit = placeholder(c);

        /* Body. */
        patch(c, jbody, OP_JUMP_IF_FALSE, c->code_len);
        for (int i = 3; i < node->n_children; i++) {
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_POP, 0);
        }

        /* Steps: evaluate every step expression BEFORE storing any of them, so
         * each one sees the pre-step values (R7RS parallel update). The values
         * are held in anonymous locals rather than being consumed straight off
         * the stack, because a boxed variable is written with VEC_SET, which
         * needs its box and index UNDER the value — an order a bare push/store
         * pair cannot produce. The placeholder name is unspellable as a Scheme
         * symbol, so resolve_local() can never match it. */
        int n_steps = 0;
        for (int i = 0; i < vars->n_children; i++) {
            Node* b = vars->children[i];
            if (b->type == N_LIST && b->n_children >= 3) {
                compile_expr(c, b->children[2], 0);
                add_temporary_local(c, "__do_step__");
                n_steps++;
            }
        }
        int step_base = c->n_locals - n_steps;
        int step_i = 0;
        for (int i = 0; i < vars->n_children; i++) {
            Node* b = vars->children[i];
            if (!(b->type == N_LIST && b->n_children >= 3)) continue;
            int tmp_slot = c->locals[step_base + step_i].slot;
            step_i++;
            int slot = resolve_local(c, b->children[0]->symbol);
            if (slot < 0) continue;
            int boxed = 0;
            for (int li = c->n_locals - 1; li >= 0; li--)
                if (c->locals[li].slot == slot && c->locals[li].boxed) { boxed = 1; break; }
            if (boxed) {
                /* R7RS 4.2.4: every iteration binds FRESH locations. A boxed
                 * variable is one a closure captures, so the next iteration
                 * gets a new box; a closure made in this iteration keeps the
                 * old one with this iteration's value. */
                chunk_emit(c, OP_GET_LOCAL, tmp_slot);
                chunk_emit(c, OP_VEC_CREATE, 1);
                chunk_emit(c, OP_SET_LOCAL, slot);
            } else {
                chunk_emit(c, OP_GET_LOCAL, tmp_slot);
                chunk_emit(c, OP_SET_LOCAL, slot);
            }
        }
        for (int i = 0; i < n_steps; i++) chunk_emit(c, OP_POP, 0);
        c->n_locals -= n_steps;

        /* A boxed variable without a step is rebound to a fresh box holding
         * its current value (its implicit step is the variable itself). */
        for (int i = 0; i < vars->n_children; i++) {
            Node* b = vars->children[i];
            if (b->type == N_LIST && b->n_children >= 3) continue;
            Local* local = &c->locals[saved_locals + i];
            if (!local->boxed) continue;
            chunk_emit(c, OP_GET_LOCAL, local->slot);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            chunk_emit(c, OP_VEC_REF, 0);
            chunk_emit(c, OP_VEC_CREATE, 1);
            chunk_emit(c, OP_SET_LOCAL, local->slot);
        }

        chunk_emit(c, OP_LOOP, loop_top);
        patch(c, jexit, OP_JUMP, c->code_len);
    } else {
        /* Malformed `(do (bindings))` with no test clause: still leave exactly
         * one value, so the caller's balancing OP_POP has something to take. */
        chunk_emit(c, OP_NIL, 0);
    }

    /* Drop the loop variables, keeping the result on top (LE-10). */
    int scoped_locals = c->n_locals - saved_locals;
    if (scoped_locals > 0) chunk_emit(c, OP_POPN, scoped_locals);
    for (int i = saved_locals; i < c->n_locals; i++) {
        free(c->locals[i].name);
        c->locals[i].name = NULL;
    }
    c->n_locals = saved_locals;
    c->scope_depth--;
    return;
}

/**
 * @brief Queue a re-snapshot for every one of @p func's OWN is_local
 *        upvalues whose enclosing_slot falls inside the currently active
 *        letrec range (g_letrec_open_base/count — see compile_form_letrec()),
 *        against g_letrec_current_slot (the slot @p func's OWN closure is
 *        about to be stored into). A no-op whenever no letrec is presently
 *        elaborating its initializers (the common case), or for a nested
 *        (non-top-level) lambda that isn't one of a letrec's own bindings.
 *        The caller's enclosing compile_form_letrec()/letrec_star() drains
 *        the queue (drain_letrec_patches()) once every sibling binding has
 *        been stored to its final slot.
 *
 *        This is the non-top-level counterpart of the native-151 open-slot
 *        loop below: a top-level is_local upvalue is safe to leave as a LIVE
 *        alias into its enclosing frame (main's frame never returns), but a
 *        letrec's enclosing frame can return while its bound closures are
 *        still alive, so those upvalues are re-snapshotted BY VALUE instead,
 *        once, after the fact (see NATIVE_CALL 131 in vm_native.c).
 */
static void compile_patch_letrec_upvalues(FuncChunk* func) {
    if (g_letrec_open_count <= 0 || func->enclosing != g_letrec_open_chunk) return;
    for (int i = 0; i < func->n_upvalues; i++) {
        if (!func->upvalues[i].is_local) continue;
        int slot = func->upvalues[i].enclosing_slot;
        if (slot < g_letrec_open_base || slot >= g_letrec_open_base + g_letrec_open_count)
            continue;
        queue_letrec_patch(g_letrec_current_slot, i, slot);
    }
}

/**
 * @brief Compile `(lambda rest-symbol body...)` (the fully-variadic form,
 *        a bare symbol instead of a parameter list): all call arguments
 *        are packed into a single list bound to that symbol (OP_PACK_REST
 *        0 at entry), then compiles the body into a separate FuncChunk,
 *        inlines it into @p c (remapping constant-pool indices, internal
 *        jump targets, and nested closures' PC constants), and emits the
 *        upvalue-capturing OP_CLOSURE.
 */
static void compile_form_lambda(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    /* Variadic: all arguments collected into a single list parameter */
    FuncChunk func; chunk_init_arrays(&func);
    func.enclosing = c;
    func.param_count = VM_FUNC_ARITY_VARIADIC; /* PACK_REST at entry */
    add_local(&func, node->children[1]->symbol); /* rest list at local 0 */
    /* Emit PACK_REST 0 at function entry: pack ALL args into list at local 0 */
    chunk_emit(&func, OP_PACK_REST, 0);

    /* SW-25: box the rest parameter when the body both mutates and captures
     * it (must follow OP_PACK_REST, which reads the raw argument window). */
    {
        int n_bodies = 0;
        Node** body_nodes = vm_collect_body_nodes(node, 2, &n_bodies);
        vm_box_mutable_captured_params(&func, body_nodes, n_bodies);
        free(body_nodes);
    }

    vm_compile_scope_body(&func, node, 2, func.n_locals, 1);
    chunk_emit(&func, OP_RETURN, 0);

    int cfunc = chunk_add_const(c, INT_VAL(0));
    int jover = placeholder(c);
    int func_start = c->code_len;
    c->constants[cfunc].as.i = VM_PACK_FUNC_ARITY(func_start, func.param_count);

    int* const_map2 = vm_alloc_const_map(func.n_constants);
    if (!const_map2) {
        vm_compile_error("unable to allocate closure constant map", NULL);
        chunk_free_arrays(&func);
        return;
    }
    for (int i = 0; i < func.n_constants; i++)
        const_map2[i] = chunk_add_const(c, func.constants[i]);
    for (int i = 0; i < func.code_len; i++) {
        if (func.code[i].op == OP_CLOSURE || func.code[i].op == OP_CLOSURE_LONG) {
            int ci = vm_closure_const_index(func.code[i]);
            int parent_ci = const_map2[ci];
            c->constants[parent_ci].as.i += func_start;
        }
    }
    for (int i = 0; i < func.code_len; i++) {
        Instr fi = func.code[i];
        if (fi.op == OP_CONST) fi.operand = const_map2[fi.operand];
        if (fi.op == OP_JUMP || fi.op == OP_JUMP_IF_FALSE || fi.op == OP_LOOP || fi.op == OP_PUSH_HANDLER)
            fi.operand += func_start;
        if (fi.op == OP_CLOSURE || fi.op == OP_CLOSURE_LONG)
            vm_remap_closure_constant(&fi, const_map2);
        chunk_emit_instr(c, fi);
    }
    patch(c, jover, OP_JUMP, c->code_len);
    int n_upvals = func.n_upvalues;
    for (int i = 0; i < n_upvals; i++) {
        chunk_emit(c, func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                   func.upvalues[i].enclosing_slot);
    }
    chunk_emit_closure(c, cfunc, n_upvals);
    /* Same open-slot conversion compile_form_lambda_2() performs — a
     * fully-variadic lambda must see enclosing `set!`s (and have its own
     * `set!`s be visible) through a live reference, not a stale by-value
     * capture. */
    if (c->enclosing == NULL) {
        for (int i = 0; i < n_upvals; i++) {
            if (!func.upvalues[i].is_local) continue;
            if (vm_slot_is_iteration_binding(c, func.upvalues[i].enclosing_slot)) continue;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, 151);
            chunk_emit(c, OP_POP, 0);
        }
    } else {
        for (int i = 0; i < n_upvals; i++) {
            if (func.upvalues[i].is_local) continue;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, 252);
            chunk_emit(c, OP_POP, 0);
        }
        compile_patch_letrec_upvalues(&func);
    }
    free(const_map2);
    chunk_free_arrays(&func);
    return;
}

/**
 * @brief Compile `(lambda (params... [. rest]) body...)`, the standard
 *        fixed/dotted-parameter-list form (compile_form_lambda() handles
 *        the fully-variadic bare-symbol form). Compiles the body into a
 *        separate FuncChunk, packing any dotted rest parameter via
 *        OP_PACK_REST, inlines it into @p c the same way
 *        compile_form_lambda() does, and — for closures defined at the
 *        top level with locally-captured (is_local) upvalues — additionally
 *        converts each such upvalue to an open (by-reference) slot via
 *        native call 151/252 so later `set!`s on the captured variable are
 *        visible to the closure.
 */
static void compile_form_lambda_2(FuncChunk* c, Node* node, int tail) {
    Node* head = node->children[0];
    (void)head; (void)tail;
    Node* params = node->children[1];
    FuncChunk func; chunk_init_arrays(&func);
    func.enclosing = c;

    /* Check for dot notation: (x y . rest). A bare `.` marks the variadic
     * tail; `|.|` (R7RS 7.1.1 vertical-line spelling) is an ordinary
     * parameter NAMED "." and must not trigger this (is_verbatim). */
    int has_rest = 0;
    int fixed_params = params->n_children;
    for (int i = 0; i < params->n_children; i++) {
        if (params->children[i]->type == N_SYMBOL && !params->children[i]->is_verbatim &&
            eshkol_syntax_base_is(params->children[i]->symbol, ".")) {
            has_rest = 1;
            fixed_params = i; /* params before the dot */
            break;
        }
    }
    if (!vm_check_declared_arity(fixed_params, "lambda")) {
        chunk_free_arrays(&func);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    func.param_count = fixed_params;

    for (int i = 0; i < fixed_params; i++)
        add_local(&func, params->children[i]->symbol);
    if (has_rest && fixed_params + 2 <= params->n_children) {
        /* Rest parameter name is after the dot */
        add_local(&func, params->children[fixed_params + 1]->symbol);
        /* At function entry: pack extra args from fp+fixed_params to sp into list */
        chunk_emit(&func, OP_PACK_REST, fixed_params);
        func.param_count = VM_FUNC_ARITY_VARIADIC;
    }

    /* SW-25: box parameters that the body both `set!`s and captures. */
    {
        int n_bodies = 0;
        Node** body_nodes = vm_collect_body_nodes(node, 2, &n_bodies);
        vm_box_mutable_captured_params(&func, body_nodes, n_bodies);
        free(body_nodes);
    }

    vm_compile_scope_body(&func, node, 2, func.n_locals, 1);
    chunk_emit(&func, OP_RETURN, 0);

    /* Emit: JUMP over lambda body, then body, then CLOSURE */
    int cfunc = chunk_add_const(c, INT_VAL(0));
    int jover = placeholder(c);
    int func_start = c->code_len;
    c->constants[cfunc].as.i = VM_PACK_FUNC_ARITY(func_start, func.param_count);

    int* const_map2 = vm_alloc_const_map(func.n_constants);
    if (!const_map2) {
        vm_compile_error("unable to allocate closure constant map", NULL);
        chunk_free_arrays(&func);
        return;
    }
    for (int i = 0; i < func.n_constants; i++)
        const_map2[i] = chunk_add_const(c, func.constants[i]);

    /* Adjust nested CLOSURE PC constants */
    for (int i = 0; i < func.code_len; i++) {
        if (func.code[i].op == OP_CLOSURE || func.code[i].op == OP_CLOSURE_LONG) {
            int ci = vm_closure_const_index(func.code[i]);
            int parent_ci = const_map2[ci];
            c->constants[parent_ci].as.i += func_start;
        }
    }

    for (int i = 0; i < func.code_len; i++) {
        Instr fi = func.code[i];
        if (fi.op == OP_CONST) fi.operand = const_map2[fi.operand];
        if (fi.op == OP_JUMP || fi.op == OP_JUMP_IF_FALSE || fi.op == OP_LOOP || fi.op == OP_PUSH_HANDLER)
            fi.operand += func_start;
        if (fi.op == OP_CLOSURE || fi.op == OP_CLOSURE_LONG)
            vm_remap_closure_constant(&fi, const_map2);
        chunk_emit_instr(c, fi);
    }
    patch(c, jover, OP_JUMP, c->code_len);

    /* Push upvalue captures from enclosing scope before creating closure */
    int n_upvals = func.n_upvalues;
    for (int i = 0; i < n_upvals; i++) {
        chunk_emit(c, func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                   func.upvalues[i].enclosing_slot);
    }
    chunk_emit_closure(c, cfunc, n_upvals);
    /* Convert upvalues to open slots for set! mutation visibility.
     * For is_local upvalues at top level: use NATIVE_CALL 151 (direct open slot).
     * For non-local upvalues: use NATIVE_CALL 252 to propagate parent's open slot. */
    if (c->enclosing == NULL) {
        for (int i = 0; i < n_upvals; i++) {
            if (!func.upvalues[i].is_local) continue;
            if (vm_slot_is_iteration_binding(c, func.upvalues[i].enclosing_slot)) continue;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, 151);
            chunk_emit(c, OP_POP, 0);
        }
    } else {
        /* Inside a function: only propagate open slots from parent.
         * DON'T create new open slots for local captures (the function's
         * stack frame will be destroyed on return, making them invalid). */
        for (int i = 0; i < n_upvals; i++) {
            if (!func.upvalues[i].is_local) {
                /* Captured from parent's upvalue — propagate parent's open slot if any */
                chunk_emit(c, OP_DUP, 0);
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
                chunk_emit(c, OP_NATIVE_CALL, 252);
                chunk_emit(c, OP_POP, 0);
            }
        }
        /* is_local captures get no LIVE alias here (comment above), but one
         * that targets a sibling in an actively-elaborating letrec still
         * needs its stale by-value NIL corrected — see
         * compile_patch_letrec_upvalues(). */
        compile_patch_letrec_upvalues(&func);
    }
    free(const_map2);
    chunk_free_arrays(&func);
    return;
}

/**
 * @brief Is @p n the reader's representation of a quoted symbol, i.e. `'sym`
 *        (equivalently the list `(quote sym)`)?
 *
 * The VM reader lowers `'x` to the two-element list `(quote x)` (vm_parser.c),
 * so this is the shape a with-region region NAME arrives in.
 */
static int is_quoted_symbol(Node* n) {
    return n && n->type == N_LIST && n->n_children == 2 &&
           is_sym(n->children[0], "quote") &&
           n->children[1] && n->children[1]->type == N_SYMBOL;
}

/* Region names use the reader's `'name` spelling. Explicit `(quote name)` is
 * a valid expression body, despite having the same list shape. */
static int is_quoted_symbol_sugar(Node* n) {
    return n && n->is_quote_sugar && is_quoted_symbol(n);
}

/**
 * @brief Compile `(with-region [spec] body ...)` — the VM lowering of the OALR
 *        lexically-scoped region form.
 *
 * TWO DEFECTS THIS REPLACES. The previous lowering was
 *
 *     for (int i = 1; i < node->n_children; i++)
 *         compile_expr(c, node->children[i], tail && i == last);
 *
 * which got the form wrong in two independent ways:
 *
 *  1. NO `OP_POP` FOR NON-FINAL BODY EXPRESSIONS. Every body expression leaves
 *     its value on the operand stack, so a multi-expression body stranded one
 *     value per non-final expression. This is NOT benign on the VM: top-level
 *     bindings live in stack slots that the compiler hands out by counting
 *     (`add_local`), and the top-level driver emits exactly ONE `OP_POP` per
 *     expression that grew no local (eshkol_vm.c). Strand N extra values and
 *     every subsequent top-level `define` is assigned a slot that is already
 *     occupied by junk — the same slot-shift corruption documented on
 *     compile_form_require() above, in the opposite direction. Lowered exactly
 *     like `begin` now: discard all but the last.
 *
 *  2. THE REGION SPECIFIER WAS COMPILED AS AN EXPRESSION. The documented
 *     surface syntax (docs/reference/runtime/memory-model.md) is
 *
 *         (with-region body ...)              ; anonymous
 *         (with-region 'name body ...)        ; named
 *         (with-region ('name size) body ...) ; named + size hint in bytes
 *
 *     The specifier is DECLARATIVE — it names and sizes the arena. Compiling
 *     it as an expression made `'name` a stray value push (see defect 1), and
 *     made `('name size)` a CALL of the symbol `name` with argument `size`,
 *     i.e. a hard "not a function" runtime error on a documented spelling.
 *     The specifier is now recognised and skipped, as the native front end
 *     does (lib/frontend/parser.cpp, ESHKOL_WITH_REGION_OP).
 *
 * HOW THE BODY IS BRACKETED. Native emits
 * region_create/region_push/eshkol_region_enter around the body and tears it
 * down through the single shared teardown primitive `eshkol_region_unwind_to()`
 * (llvm_codegen.cpp codegenWithRegion), which promotes the body result one
 * region level out before the arena dies. The VM now emits the counterpart of
 * exactly that shape:
 *
 *     OP_CONST <size-hint or 0>
 *     OP_NATIVE_CALL 2213     ; heap_region_push + bracket mark
 *     OP_POP                  ; 2213's unspecified value
 *     <body ...>              ; non-final expressions each followed by OP_POP
 *     OP_NATIVE_CALL 2214     ; vm_region_bracket_unwind_to
 *
 * Two properties of that sequence are load-bearing.
 *
 * The body result is left ON the operand stack across 2214. The Stage-1
 * evacuator (lib/backend/vm_region_evac.c) decides what escapes by marking
 * from the VM root set, and the operand stack is a root — so "the result is
 * promoted" is not a special case in the teardown, it is the ordinary
 * consequence of the result still being reachable. Popping it first would
 * hand the evacuator a value nothing points at.
 *
 * The final body expression is compiled NON-TAIL even when the form itself is
 * in tail position. A tail call would jump away from the frame and skip 2214,
 * leaving the region open forever; native has the same constraint for the same
 * reason (its unwind must run before the arena dies). The cost is one lost
 * tail-call opportunity per region body, and it is paid deliberately.
 *
 * The user-reachable handle surface (`region-open` / `region-close`, native
 * 2210-2212) is NOT part of this: it remains bookkeeping-only on the VM, sharing
 * the native handle protocol with reclaim = 0 (tests/vm_parity/PARITY.tsv).
 * Promoting it to a reclaiming close is Stage-2.
 */
static void compile_form_with_region(FuncChunk* c, Node* node, int tail) {
    /* Recognise the optional region specifier. The reader records whether a
     * quote list came from `'` syntax, so explicit `(quote name)` remains an
     * ordinary body expression. */
    (void)tail;   /* a region body is never a tail call */

    int body_start = 1;
    int64_t size_hint = 0;
    Node* spec = node->children[1];
    if (is_quoted_symbol_sugar(spec)) {
        body_start = 2;                              /* (with-region 'name …) */
    } else if (spec && spec->type == N_LIST && spec->n_children >= 1 &&
               spec->n_children <= 2 && is_quoted_symbol_sugar(spec->children[0])) {
        body_start = 2;                       /* (with-region ('name size) …) */
        /* The size hint is the arena tuning knob documented in
         * docs/reference/runtime/memory-model.md: a region whose whole step
         * fits in one block keeps peak RSS flat instead of walking it upward
         * through geometric block doubling. It is a hint only — nothing about
         * the form's value or effects depends on it. */
        Node* sz = (spec->n_children == 2) ? spec->children[1] : NULL;
        if (sz && sz->type == N_NUMBER) {
            double v = sz->is_int ? (double)sz->ival : sz->numval;
            if (v > 0 && v < 1e12) size_hint = (int64_t)v;
        }
    }

    if (body_start >= node->n_children) {
        /* Native rejects this at parse time. Mark it as a fatal compile error;
         * the NIL keeps chunk construction balanced until the driver refuses
         * to execute the failed program. */
        vm_compile_error("with-region requires at least one body expression", NULL);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    int ci = chunk_add_const(c, INT_VAL(size_hint));
    if (ci >= 0) chunk_emit(c, OP_CONST, ci); else chunk_emit(c, OP_NIL, 0);
    chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_REGION_EVAC_PUSH);
    chunk_emit(c, OP_POP, 0);

    int toplevel = vm_at_top_level(c);
    int locals_before = c->n_locals;
    if (toplevel) {
        /* At top level a body definition is a top-level definition, visible
         * after the region, as natively (SW-240). */
        vm_compile_toplevel_sequence(c, node, body_start);
    } else {
        /* Inside a procedure the body is a scope, compiled like `let ()`'s,
         * so an internal definition gets a local slot (boxed when captured).
         * Compiled as bare expressions, `(define t ...)` built its box and
         * dropped it, and every later reference to `t` read an unrelated
         * slot: (vector-ref <that slot> 0) answered () and the body ran on
         * it silently until SW-221 made the accessor refuse. */
        int saved_locals = c->n_locals;
        c->scope_depth++;
        vm_compile_scope_body(c, node, body_start, saved_locals, 0);
        c->scope_depth--;
    }

    chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_REGION_EVAC_POP);
    if (toplevel) vm_end_toplevel_sequence(c, locals_before);
}

/**
 * @brief Core expression compiler: dispatches on Node @p node's type/head
 *        symbol and emits the corresponding bytecode into chunk @p c.
 *
 * Handles macro expansion (checked first), literals (number/string/bool),
 * variable references (resolving local slots, walking the enclosing
 * FuncChunk chain to build Lox-style upvalue-capture relay chains for
 * outer-scope variables, unboxing `set!`-mutated+captured locals/upvalues
 * read through their 1-element box vector, and the special guard
 * exception-variable slot -99 -> OP_GET_EXN), function application (with
 * tail calls when @p tail is set), and the built-in primitive operators
 * (arithmetic, comparisons, cons/car/cdr, vector/string ops, call/cc,
 * etc.). Most substantial special forms (cond/case/let family/define/
 * set!/do/lambda/guard/dynamic-wind/delay/parameterize/let-values/
 * with-exception-handler/define-record-type/require/with-region) are
 * delegated to the
 * dedicated compile_form_*() functions above; `if` and the arithmetic/
 * comparison primitives remain compiled inline here.
 * @p tail indicates whether @p node is in tail position, enabling
 * OP_TAIL_CALL instead of OP_CALL for the final call in a function body.
 */
static int vm_node_contains_symbol(const Node* node, const char* name) {
    if (!node) return 0;
    if (node->type == N_SYMBOL && strcmp(node->symbol, name) == 0) return 1;
    for (int i = 0; i < node->n_children; ++i)
        if (vm_node_contains_symbol(node->children[i], name)) return 1;
    return 0;
}

static int vm_case_name_conflicts(FuncChunk* c, Node* tree, const char* name) {
    if (vm_node_contains_symbol(tree, name)) return 1;
    for (FuncChunk* frame = c; frame; frame = frame->enclosing)
        for (int i = 0; i < frame->n_locals; ++i)
            if (strcmp(frame->locals[i].name, name) == 0) return 1;
    return 0;
}

typedef struct {
    Node** nodes;
    int count;
    int capacity;
} VmCaseBuilder;

static Node* vm_case_new_node(VmCaseBuilder* b, NodeType type) {
    Node* n = make_node(type);
    if (!n) return NULL;
    if (b->count == b->capacity) {
        int next = b->capacity ? b->capacity * 2 : 32;
        Node** grown = (Node**)realloc(b->nodes, (size_t)next * sizeof(Node*));
        if (!grown) { free(n); return NULL; }
        b->nodes = grown;
        b->capacity = next;
    }
    b->nodes[b->count++] = n;
    return n;
}

static Node* vm_case_symbol(VmCaseBuilder* b, const char* name) {
    Node* n = vm_case_new_node(b, N_SYMBOL);
    if (n) macro_node_set_symbol(n, name);
    return n;
}

static Node* vm_case_clause_apply(VmCaseBuilder* b, Node* clause, Node* args) {
    Node* app = vm_case_new_node(b, N_LIST);
    Node* app_sym = vm_case_symbol(b, "__vm_case_lambda_apply_internal__");
    Node* lam = vm_case_new_node(b, N_LIST);
    Node* lam_sym = vm_case_symbol(b, "lambda");
    add_child(app, app_sym);
    add_child(app, lam);
    add_child(app, args);
    add_child(lam, lam_sym);
    add_child(lam, clause->children[0]);
    for (int i = 1; i < clause->n_children; ++i)
        add_child(lam, clause->children[i]);
    return app;
}

static void vm_case_free_builder(VmCaseBuilder* b) {
    for (int i = 0; i < b->count; ++i) {
        free(b->nodes[i]->children);
        macro_node_free_symbol(b->nodes[i]);
        free(b->nodes[i]);
    }
    free(b->nodes);
    memset(b, 0, sizeof(*b));
}

static void compile_expr_impl(FuncChunk* c, Node* node, int tail) {
    if (node && node->type == N_SYMBOL) vm_resolve_colored_identifier(c, node);
    if (node && node->type == N_SYMBOL) {
        const char* target = vm_import_target(node->symbol);
        if (target) macro_node_set_symbol(node, target);
    } else if (node && node->type == N_LIST && node->n_children > 0 &&
               node->children[0]->type == N_SYMBOL) {
        const char* target = vm_import_target(node->children[0]->symbol);
        if (target) macro_node_set_symbol(node->children[0], target);
    }
    if (!node) return;

    /* ── Opt-in per-form EXECUTION coverage (D-03) ──────────────────────────
     * The VM's other two coverage markers fire only from builtin dispatch, so
     * every construct lowered inline here — the arithmetic and comparison
     * opcode fast paths, and `if`/`let`/`cond`/`do`/`lambda` and the rest of
     * the special forms — emitted NO VM evidence at all. `(display (+ 1 2))`
     * produced no trace file whatsoever, while native recorded six records
     * for the same program, so the cross-engine differential gate could never
     * credit `+`, `-`, `*` or any special form no matter how many programs
     * exercised them.
     *
     * The marker goes at the HEAD of the form, before its operands: reaching
     * it means control actually entered this construct, so an untaken branch
     * still earns nothing. It is emitted only when
     * ESHKOL_LANGUAGE_COVERAGE_TRACE_DIR was set at compile time, which is the
     * same switch the native engine's instrumentation honours; normal
     * compilation emits no extra instruction. It precedes the macro check so a
     * macro use is recorded under its own name as well as its expansion. */
    if (g_macro_total_expansions > kVmMacroMaxExpansions ||
        g_macro_total_syn_nodes > kVmMacroMaxSynNodes) {
        return;
    }

    if (node->type == N_LIST && node->n_children > 0 &&
        node->children[0]->type == N_SYMBOL && node->children[0]->symbol &&
        vm_language_coverage_compilation_enabled()) {
        uint32_t form_hash =
            vm_language_coverage_name_hash(node->children[0]->symbol);
        if (form_hash) chunk_emit(c, OP_LANGUAGE_COVERAGE_FORM, (int)form_hash);
    }

    /* Check for macro expansion — must come before all other dispatch.
     * A keyword is a macro here unless a newer lexical binding of its exact
     * spelling is in scope (a caller's local, or a binder of the same
     * expansion for a colored head). */
    if (g_macro_total_expansions > kVmMacroMaxExpansions ||
        g_macro_total_syn_nodes > kVmMacroMaxSynNodes) {
        return;
    }

    if (node->type == N_LIST && node->n_children > 0 &&
        node->children[0]->type == N_SYMBOL) {
        Node* head = node->children[0];
        VmMacro* macro = vm_macro_lookup_node((const MacroNode*)head);
        if (macro && vm_macro_shadowed(c, head, macro)) macro = NULL;
        if (macro) {
            MacroNode* expanded = vm_macro_expand(macro, (const MacroNode*)node);
            if (!expanded) {
                vm_compile_error("macro expansion failed", macro->name);
                chunk_emit(c, OP_NIL, 0);
                return;
            }
            compile_expr(c, (Node*)expanded, tail);
            /* Note: expanded node leaked — acceptable for compiler lifetime */
            return;
        }
        vm_resolve_colored_identifier(c, head);
    }

    if (node->type == N_NUMBER) {
        if (node->is_bignum) {
            /* Integer literal (or rational numerator/denominator) beyond
             * int64 (SW-155/SW-156): emit its exact decimal digit text as a
             * packed string constant, then build the bignum from it at
             * runtime via native 351 (bignum_from_string) — the same
             * digit-to-limbs routine the arithmetic runtime and the `read`
             * datum reader already use, so the constant is exact rather than
             * the double vm_parser.c used to fall back to. */
            compile_packed_string_literal(c, node->string_data, node->string_len);
            chunk_emit(c, OP_NATIVE_CALL, 351 /* bignum_from_string */);
            return;
        }
        double v = node->numval;
        if (node->is_char) {
            /* Character literal (#\x): push the codepoint, then tag it as a
             * VAL_CHAR at runtime so display/char? distinguish it from an int
             * (native 228). Using an int constant + native call keeps the ESKB
             * constant pool format unchanged. */
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)v)));
            chunk_emit(c, OP_NATIVE_CALL, 228);
        } else if (node->is_int)
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(node->ival)));
        else if (!node->is_inexact && v == (int64_t)v && fabs(v) < 1e15)
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)v)));
        else
            chunk_emit(c, OP_CONST, chunk_add_const(c, FLOAT_VAL(v)));
        return;
    }

    if (node->type == N_BOOL) {
        chunk_emit(c, node->numval ? OP_TRUE : OP_FALSE, 0);
        return;
    }

    if (g_macro_total_expansions > kVmMacroMaxExpansions ||
        g_macro_total_syn_nodes > kVmMacroMaxSynNodes) {
        return;
    }

    if (node->type == N_LIST && node->n_children > 0 &&
        is_sym(node->children[0], "cond-expand")) {
        compile_form_cond_expand(c, node, tail);
        return;
    }

    /* String literal — encode as a constant with embedded string data.
     * We use a special convention: the constant's .as.ptr field stores
     * a negative index into a string table. At runtime, OP_CONST for
     * a string constant allocates it on the heap.
     * Simpler approach: use OP_NATIVE_CALL 56 with string ID. */
    if (node->type == N_STRING) {
        /* String literal → emit packed char data + a native call to build the
         * heap string at runtime. */
        compile_packed_string_literal(c, node->string_data, node->string_len);
        return;
    }

    if (node->type == N_SYMBOL) {
        if (eshkol_syntax_base_is(node->symbol, "#t")) { chunk_emit(c, OP_TRUE, 0); return; }
        if (eshkol_syntax_base_is(node->symbol, "#f")) { chunk_emit(c, OP_FALSE, 0); return; }
        char capture_key[192];
        const char* capture_name = vm_macro_capture_name(node, capture_key,
                                                         sizeof(capture_key));
        /* Variable lookup: local → enclosing (upvalue) → error */
        int slot = resolve_macro_local(c, node);
        if (slot == -99) {
            /* Special: guard exception variable → use OP_GET_EXN */
            chunk_emit(c, OP_GET_EXN, 0);
            return;
        }
        if (slot >= 0) {
            chunk_emit(c, OP_GET_LOCAL, slot);
            vm_emit_binding_read(c, vm_local_binding_id(c, slot));
            /* If boxed, unbox: the local holds a vector, read element 0 */
            for (int li = c->n_locals - 1; li >= 0; li--) {
                if (c->locals[li].slot == slot && c->locals[li].boxed) {
                    chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
                    chunk_emit(c, OP_VEC_REF, 0);
                    break;
                }
            }
            return;
        }
        /* Check enclosing scopes for upvalue (walk entire scope chain).
         * If the variable is found N levels up, each intermediate level
         * must also capture it as an upvalue (relay chain).
         * This implements Lox-style upvalue chains. */
        {
            /* Build the chain of FuncChunks from current to root */
            VmChunkChain chain;
            int depth = vm_chunk_chain_open(&chain, c);

            /* Search from the NEAREST enclosing scope outward. chain[0] is the
             * current chunk and chain[depth-1] is `main`, and the VM binds every
             * top-level define to a stack slot in `main` (see resolve_local's
             * note), so walking outermost-first resolved a free variable to the
             * TOP-LEVEL binding whenever one shared its name — the inverse of
             * lexical scoping. `(define qg 100.0) (define (g qg) ((lambda (t)
             * (* qg t)) 2.0))` returned 200 instead of 3, silently, because the
             * lambda captured main's `qg` rather than g's parameter. Nearest
             * binding wins, as R7RS 4.1.1 requires. */
            for (int d = 1; d < depth; d++) {
                int enc_slot = resolve_macro_local(chain.items[d], node);
                if (enc_slot >= 0) {
                    /* Found at level d. Check if it's boxed at the source. */
                    int var_boxed = 0;
                    for (int li = chain.items[d]->n_locals - 1; li >= 0; li--) {
                        if (chain.items[d]->locals[li].slot == enc_slot && chain.items[d]->locals[li].boxed) {
                            var_boxed = 1; break;
                        }
                    }

                    /* Ensure each level from d-1 down to 0 captures this as an upvalue. */
                    int prev_slot = enc_slot;
                    int prev_is_local = 1;

                    for (int level = d - 1; level >= 0; level--) {
                        FuncChunk* fc = chain.items[level];
                        int uv_idx = -1;
                        for (int i = 0; i < fc->n_upvalues; i++) {
                            if (strcmp(fc->upvalues[i].name, capture_name) == 0) {
                                uv_idx = fc->upvalues[i].index;
                                break;
                            }
                        }
                        if (uv_idx < 0 && chunk_ensure_upvalue_cap(fc, fc->n_upvalues + 1)) {
                            uv_idx = fc->n_upvalues;
                            fc->upvalues[fc->n_upvalues].name = strdup(capture_name);
                            fc->upvalues[fc->n_upvalues].enclosing_slot = prev_slot;
                            fc->upvalues[fc->n_upvalues].index = uv_idx;
                            fc->upvalues[fc->n_upvalues].is_local = prev_is_local;
                            fc->upvalues[fc->n_upvalues].boxed = var_boxed;
                            fc->n_upvalues++;
                        } else if (uv_idx < 0) {
                            vm_compile_error("unable to allocate closure capture storage",
                                             "the compiler could not grow the free-variable table");
                        }
                        prev_slot = uv_idx;
                        prev_is_local = 0;
                    }

                    /* Emit GET_UPVALUE for the innermost (current) scope */
                    int final_uv = -1;
                    int final_boxed = 0;
                    for (int i = 0; i < c->n_upvalues; i++) {
                        if (strcmp(c->upvalues[i].name, capture_name) == 0) {
                            final_uv = c->upvalues[i].index;
                            final_boxed = c->upvalues[i].boxed;
                            break;
                        }
                    }
                    if (final_uv >= 0) {
                        chunk_emit(c, OP_GET_UPVALUE, final_uv);
                        vm_emit_binding_read(c, vm_local_binding_id(chain.items[d], enc_slot));
                        /* Unbox if the captured variable is boxed */
                        if (final_boxed) {
                            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
                            chunk_emit(c, OP_VEC_REF, 0);
                        }
                        vm_chunk_chain_close(&chain);
                        return;
                    }
                }
            }
            vm_chunk_chain_close(&chain);
        }
        if (strcmp(node->symbol, "??") == 0) {
            /* An unbound `??` is a synthesis hole (ADR-0052). Holes are
             * completed by the native compiler's type checker; this compiler
             * has none, so it names the hole instead of reading it as data. */
            vm_compile_error("synthesis hole ?? is completed by the native compiler "
                             "(eshkol-run -r or a native build); the bytecode compiler does not complete holes",
                             node->symbol);
            chunk_emit(c, OP_NIL, 0);
        } else if (node->symbol[0] == '?') {
            compile_symbol_literal(c, node->symbol);
        } else if (is_sym(node, "compose")) {
            compile_compose_procedure(c);
        } else if (vm_private_import_matches_unqualified(node->symbol)) {
            vm_compile_error("module-private binding is not visible to this importer",
                             node->symbol);
            chunk_emit(c, OP_NIL, 0);
        } else if (vm_eval_unbound(node->symbol)) {
            chunk_emit(c, OP_NIL, 0);
        } else {
            /* A closure or delayed body may run after another REPL input or
             * later definition has created this binding. Preserve its spelling
             * in the bytecode so a read consults the executing VM's globals. */
            compile_packed_string_literal(c, node->symbol, strlen(node->symbol));
            chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_LATE_GLOBAL_READ);
        }
        return;
    }

    if (node->type != N_LIST || node->n_children == 0) { chunk_emit(c, OP_NIL, 0); return; }

    Node* head = node->children[0];
    if (!vm_eval_allow_head(c, head)) { chunk_emit(c, OP_NIL, 0); return; }

    // Check written operands before either opcode specialization or generic
    // call lowering. Data, syntax bodies and lists passed via apply are not
    // argument vectors. Macro expansion has already run at this point.
    if (node->n_children - 1 > ESHKOL_MAX_CALL_ARGUMENTS) {
        static const char* const syntax[] = {
            "begin", "if", "cond", "case", "match", "when", "unless", "and", "or",
            "quote", "quasiquote", "do", "lambda", "case-lambda", "define",
            "let", "let*", "letrec", "letrec*", "let-values", "let*-values",
            "guard", "parameterize", "with-region", "define-library", "import",
            "export", "provide", "define-syntax", "let-syntax", "letrec-syntax",
            "define-record-type", "define-layout", "define-type", "include", "include-ci"
        };
        int is_syntax = 0;
        for (size_t i = 0; i < sizeof(syntax) / sizeof(syntax[0]); i++) {
            if (is_sym(head, syntax[i])) { is_syntax = 1; break; }
        }
        if (!is_syntax || vm_head_user_rebound(c, head)) {
            char message[128];
            snprintf(message, sizeof(message),
                     "A call takes at most %d arguments; this one passes %d",
                     ESHKOL_MAX_CALL_ARGUMENTS, node->n_children - 1);
            vm_compile_error(message, NULL);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
    }
    if (vm_eval_ad_lower(c, node)) return;

    if (is_sym(head, "differentiate") && !vm_head_user_rebound(c, head) && node->n_children >= 2) {
        Node* mode = node->children[1];
        if (mode && mode->type == N_LIST && mode->n_children == 2 &&
            is_sym(mode->children[0], "quote") &&
            (is_sym(mode->children[1], "numeric") || is_sym(mode->children[1], "incremental"))) {
            vm_compile_error("differentiate interpretation requires the native compiler frontend", NULL);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
    }

    /* R7RS `(newline port)` is an explicit-port primitive, not the prelude's
     * zero-argument closure. Handle it before generic head rebinding/call
     * lowering so the port operand cannot be silently discarded. */
    if (is_sym(head, "newline") && node->n_children == 3) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 2230);
        return;
    }

    /* SW-24 (ESH-0070 class): every fast path below this point dispatches on
     * the head SYMBOL alone, so a user binding that shadows a builtin name —
     * `(define + (lambda (a b) (* a b)))`, `(let ((car ...)) ...)` — was
     * silently bypassed and the opcode/native fast path ran instead
     * ((+ 3 4) printed 7). If the head symbol resolves to a binding USER
     * code created (see vm_head_user_rebound; preamble/prelude root slots
     * below the watermark do not count), compile the form as a plain call
     * through that binding — the same code the generic fallback at the end
     * of this function emits. Macros were already dispatched above, so
     * user-defined syntax is unaffected. */
    if (head->type == N_SYMBOL && head->symbol &&
        vm_head_user_rebound(c, head)) {
        int argc = node->n_children - 1;
        int saved_locals = c->n_locals;
        compile_expr(c, head, 0);  /* push the (rebound) function */
        add_temporary_local(c, "__call_func__");
        for (int i = 1; i < node->n_children; i++) {
            compile_expr(c, node->children[i], 0);
            add_temporary_local(c, "__call_arg__");
        }
        const int emit_tail_call = vm_tail_call_allowed(c, head, tail);
        if (emit_tail_call) {
            for (int i = 0; i < c->guard_pop_on_self_tail; i++)
                chunk_emit(c, OP_POP_HANDLER, 0);
        }
        /* The admission and runtime checks bind this marker to the immediate
         * call instruction. Handler cleanup must precede the marker. */
        if (vm_language_coverage_compilation_enabled()) {
            chunk_emit(c, OP_LANGUAGE_COVERAGE_CALL,
                       (int)vm_language_coverage_name_hash(head->symbol));
        }
        vm_emit_call(c, argc, emit_tail_call);
        c->n_locals = saved_locals; /* CALL consumed func+args */
        return;
    }

    if (is_sym(head, "gpu-matmul") && node->n_children == 3) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_NATIVE_CALL, 440);
        return;
    }
    if (is_sym(head, "gpu-elementwise") && node->n_children == 4) {
        int native_id = gpu_elementwise_native_id(node->children[1]);
        if (native_id >= 0) {
            int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
            compile_expr(c, node->children[2], 0);
            add_operand_local(c);
            compile_expr(c, node->children[3], 0);
            c->n_locals = __opnd_s;
            chunk_emit(c, OP_NATIVE_CALL, native_id);
            return;
        }
    }
    if (is_sym(head, "gpu-reduce") && node->n_children == 3) {
        int native_id = gpu_reduce_native_id(node->children[1]);
        if (native_id >= 0) {
            compile_expr(c, node->children[2], 0);
            /* gpu-reduce is a FULL reduction to a number, as on native: pass
             * the empty optional-argument list ("no axis"), as the prelude's
             * tensor-sum does when it is called without an axis. */
            chunk_emit(c, OP_NIL, 0);
            chunk_emit(c, OP_NATIVE_CALL, native_id);
            return;
        }
    }
    if (is_sym(head, "gpu-softmax") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 463);
        return;
    }
    if (is_sym(head, "gpu-transpose") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 416);
        return;
    }
    /* ESH-0226: (reshape tensor d1 d2 ...) — variadic trailing dims (rank >= 2).
     * Mirrors the LLVM special form (tensor_codegen.h: "Reshape tensor:
     * (reshape tensor new-dims...)"); reshape's BUILTINS-table entry is a
     * fixed 2-arg (tensor, shape) closure, so a 3+-arg call like
     * (reshape M 2 2) must have its trailing dims packed into a shape list
     * at compile time instead of going through the generic fixed-arity call
     * path (which would silently drop the extra argument). The 2-arg form
     * — (reshape tensor shape-list-or-scalar) — is untouched and still goes
     * through normal variable lookup. */
    if ((is_sym(head, "reshape") || is_sym(head, "tensor-reshape")) && node->n_children >= 4) {
        int tensor_base = c->n_locals;
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        vm_compile_operand_list(c, node, 2);
        c->n_locals = tensor_base;
        chunk_emit(c, OP_NATIVE_CALL, 415);
        return;
    }

    /* #550: (zeros d1 d2 ...) / (ones d1 d2 ...), the documented variadic
     * form (docs/API_REFERENCE.md). Their BUILTINS-table entries are fixed
     * 1-arg (shape) closures, so -- exactly as for reshape above -- the
     * dimensions are packed into the shape list the native reads, and that
     * native validates the shape. Through the generic call path a 2-arg call
     * was an arity error, so the malformed-shape check never ran. */
    if ((is_sym(head, "zeros") || is_sym(head, "ones")) && node->n_children >= 3) {
        vm_compile_operand_list(c, node, 1);
        chunk_emit(c, OP_NATIVE_CALL, is_sym(head, "zeros") ? 417 : 418);
        return;
    }

    /* #322: (arange stop) | (arange start stop) | (arange start stop step).
     * The native handler (case 419) pops exactly (start, stop, step) in that
     * stack order — bottom→top — matching the LLVM path
     * (tensor_creation_codegen.cpp::arange):
     *   (arange n)              -> arange(0, n, 1)      [0, 1, ..., n-1]
     *   (arange start stop)     -> arange(start, stop, 1)
     *   (arange start stop step)
     * arange's BUILTINS-table entry is fixed-arity-1, so the 1- and 3-arg
     * spellings cannot go through the generic builtin closure: that closure
     * loads a single local and then the 3-pop native handler reads two stale
     * stack slots for `start`/`stop`, yielding a bogus 1-element/empty tensor
     * (the reshape/arange rejection in #322 — a malformed arange result is not
     * a valid matmul operand). Emit the defaulted operands explicitly so all
     * three arities are deterministic and match native. */
    if (is_sym(head, "arange") && node->n_children >= 2 && node->n_children <= 4) {
        if (node->n_children == 2) {
            int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));   /* start */
            add_operand_local(c);
            compile_expr(c, node->children[1], 0);                     /* stop  */
            c->n_locals = __opnd_s;
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(1)));   /* step  */
        } else if (node->n_children == 3) {
            int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
            compile_expr(c, node->children[1], 0);                     /* start */
            add_operand_local(c);
            compile_expr(c, node->children[2], 0);                     /* stop  */
            c->n_locals = __opnd_s;
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(1)));   /* step  */
        } else { /* node->n_children == 4 */
            int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
            compile_expr(c, node->children[1], 0);                     /* start */
            add_operand_local(c);
            compile_expr(c, node->children[2], 0);                     /* stop  */
            add_operand_local(c);
            compile_expr(c, node->children[3], 0);                     /* step  */
            c->n_locals = __opnd_s;
        }
        chunk_emit(c, OP_NATIVE_CALL, 419);
        return;
    }

    if (is_sym(head, "utf8->string") &&
        (node->n_children < 2 || node->n_children > 4)) {
        vm_compile_error("utf8->string requires 1 to 3 arguments", NULL);
        return;
    }
    if (is_sym(head, "utf8->string") &&
        (node->n_children == 3 || node->n_children == 4)) {
        int __opnd_s = c->n_locals;
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        if (node->n_children == 4) compile_expr(c, node->children[3], 0);
        chunk_emit(c, OP_NATIVE_CALL, node->n_children == 4 ? 2218 : 2217);
        return;
    }

    if (is_sym(head, "string->utf8") &&
        (node->n_children < 2 || node->n_children > 4)) {
        vm_compile_error("string->utf8 requires 1 to 3 arguments", NULL);
        return;
    }
    /* Preserve optional character bounds instead of discarding them through
     * the one-argument builtin closure. Dedicated ids retain old bytecode. */
    if (is_sym(head, "string->utf8") &&
        (node->n_children == 3 || node->n_children == 4)) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        if (node->n_children == 4) compile_expr(c, node->children[3], 0);
        chunk_emit(c, OP_NATIVE_CALL, node->n_children == 4 ? 2216 : 2215);
        return;
    }

    /* (bytevector-copy bv start [end]) — the R7RS optional-range spellings.
     * bytevector-copy's BUILTINS-table entry is a fixed 1-arg closure, so the
     * range arguments were silently dropped and the call returned a *full*
     * copy where the native codegen raises on an out-of-range range. Emit the
     * dedicated range natives instead (vm_native.c cases 2203/2204), which
     * carry the same bounds contract as the codegen. */
    if (is_sym(head, "bytevector-copy") &&
        (node->n_children == 3 || node->n_children == 4)) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);          /* bv    */
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);          /* start */
        c->n_locals = __opnd_s;
        if (node->n_children == 4) {
            compile_expr(c, node->children[3], 0);      /* end   */
            chunk_emit(c, OP_NATIVE_CALL, 2204);
        } else {
            chunk_emit(c, OP_NATIVE_CALL, 2203);
        }
        return;
    }

    /* (bytevector-copy! to at from start [end]) — same story for the mutating
     * form, whose BUILTINS entry is a fixed 3-arg closure (vm_native.c cases
     * 2205/2206). */
    if (is_sym(head, "bytevector-copy!") &&
        (node->n_children == 5 || node->n_children == 6)) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);          /* to    */
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);          /* at    */
        add_operand_local(c);
        compile_expr(c, node->children[3], 0);          /* from  */
        add_operand_local(c);
        compile_expr(c, node->children[4], 0);          /* start */
        c->n_locals = __opnd_s;
        if (node->n_children == 6) {
            compile_expr(c, node->children[5], 0);      /* end   */
            chunk_emit(c, OP_NATIVE_CALL, 2206);
        } else {
            chunk_emit(c, OP_NATIVE_CALL, 2205);
        }
        return;
    }

    /* (tensor a b c ...) — the variadic tensor constructor.
     *
     * `tensor` is a VARIADIC special form natively (leading exact-integer dims
     * then product(dims) values, or a bare list of values, or one rectangular
     * nested collection), but the VM's BUILTINS table aliased the name to
     * make-tensor's fixed 2-arg native, so every call read only its first two
     * arguments: (tensor 2 2 1.0 2.0 3.0 4.0) built #(2 2) and a nested list
     * built (). Pack the arguments into a list (exactly like the tensor-ref
     * special form below) and let native 473 apply the real rule. */
    if (is_sym(head, "tensor") && node->n_children >= 2) {
        vm_compile_operand_list(c, node, 1);
        chunk_emit(c, OP_NATIVE_CALL, 473);
        return;
    }

    if (is_sym(head, "time")) {
        if (node->n_children != 2) {
            vm_compile_error("time requires exactly 1 argument", NULL);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
        chunk_emit(c, OP_NATIVE_CALL, 2736);
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 2741);
        return;
    }

    /* (rand dim1 dim2 ...) is the native tensor-random form. Pack its
     * dimensions once so the VM consumes exactly the written arguments and
     * validates the whole shape before allocating or generating output. */
    if (is_sym(head, "rand") && node->n_children >= 2) {
        vm_compile_operand_list(c, node, 1);
        chunk_emit(c, OP_NATIVE_CALL, 1865);
        return;
    }

    /* The public `(fg-infer! graph max-iterations)` spelling supplies the
     * native default tolerance. BUILTINS[] stores the full three-argument
     * implementation, so sending the two-argument form through its closure
     * used to read a stale stack slot; arity validation correctly exposes
     * that mismatch instead of allowing a plausible but ungrounded result. */
    if (is_sym(head, "fg-infer!") && node->n_children == 3) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_CONST, chunk_add_const(c, FLOAT_VAL(1e-8)));
        chunk_emit(c, OP_NATIVE_CALL, 523);
        return;
    }

    /* #322: (tensor-ref t i j ...) — multi-dim element read with the indices
     * spelled as separate trailing args (the native idiom, matched by the LLVM
     * path). tensor-ref's BUILTINS-table entry is a fixed 2-arg (tensor, index)
     * closure, so (tensor-ref C 0 1) otherwise loads only the first index and
     * the extra dims are silently dropped — a flat access that returns the
     * wrong element. The native handler (case 411) already accepts a *list*
     * index for multi-dim access, so pack the trailing dims into a shape list
     * at compile time (exactly like the reshape special form). The 2-arg forms
     * — (tensor-ref C flat) and (tensor-ref C (list i j)) — are untouched. */
    if ((is_sym(head, "tensor-ref") || is_sym(head, "tensor-get")) && node->n_children >= 4) {
        int tensor_base = c->n_locals;
        compile_expr(c, node->children[1], 0);          /* the tensor */
        add_operand_local(c);
        vm_compile_operand_list(c, node, 2);            /* -> (i j ...) */
        c->n_locals = tensor_base;
        chunk_emit(c, OP_NATIVE_CALL, 411);
        return;
    }

    /* #322: (tensor-set! t i j ... v) — multi-dim element write with the
     * indices spelled as separate trailing args. tensor-set!'s BUILTINS-table
     * entry is a fixed 3-arg (tensor, index, value) closure, so
     * (tensor-set! A 0 1 v) otherwise binds `value` to the *second index* and
     * drops the real value, silently no-op'ing the multi-dim write. The native
     * handler (case 412) accepts a list index, so pack the middle dims into a
     * shape list and keep the trailing value. Stack order for case 412 is
     * (tensor, index-list, value) bottom→top. The 3-arg forms —
     * (tensor-set! A flat v) and (tensor-set! A (list i j) v) — are untouched. */
    if (is_sym(head, "tensor-set!") && node->n_children >= 5) {
        compile_expr(c, node->children[1], 0);          /* the tensor */
        chunk_emit(c, OP_NIL, 0);
        for (int i = node->n_children - 2; i >= 2; i--) {
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_CONS, 0);                   /* -> (i j ...) */
        }
        compile_expr(c, node->children[node->n_children - 1], 0);  /* value */
        chunk_emit(c, OP_NATIVE_CALL, 412);
        return;
    }

    /* ── Constant Folding ── */
    /* If all operands are compile-time constants, evaluate at compile time */
    if (node->type == N_LIST && node->n_children >= 3) {
        if (head->type == N_SYMBOL) {
            /* The fold's numeric domain is decided by the literals' EXACTNESS
             * TAGS (parser: is_int = exact int64 literal, is_inexact = written
             * in float syntax), never by the folded value's shape.  Folding
             * `(- 2.0 1.0)` to the exact integer 1 because 1.0 happens to be
             * integral let the following `/` divide exactly and produce 1/3
             * where R7RS 6.2.2 requires 0.3333333333333333. */
            int all_const = 1, all_int = 1, any_inexact = 0;
            for (int i = 1; i < node->n_children; i++) {
                if (node->children[i]->type != N_NUMBER) { all_const = 0; break; }
                if (!node->children[i]->is_int) all_int = 0;
                if (node->children[i]->is_inexact) any_inexact = 1;
            }
            int is_add = eshkol_syntax_base_is(head->symbol, "+");
            int is_sub = eshkol_syntax_base_is(head->symbol, "-");
            int is_mul = eshkol_syntax_base_is(head->symbol, "*");
            /* Exact-integer fold with overflow detection. On overflow, DON'T
             * fold — fall through to the runtime reduce loops, whose ops now
             * promote to bignum (folding to a double here would silently make
             * e.g. (* 9223372036854775807 2) inexact). */
            if (all_const && all_int && (is_add || is_sub || is_mul)) {
                int64_t acc = is_mul ? 1 : 0;
                int overflow = 0;
                if (is_add) {
                    for (int i = 1; i < node->n_children; i++)
                        if (__builtin_add_overflow(acc, node->children[i]->ival, &acc)) { overflow = 1; break; }
                } else if (is_sub) {
                    acc = node->children[1]->ival;
                    for (int i = 2; i < node->n_children; i++)
                        if (__builtin_sub_overflow(acc, node->children[i]->ival, &acc)) { overflow = 1; break; }
                } else { /* is_mul */
                    for (int i = 1; i < node->n_children; i++)
                        if (__builtin_mul_overflow(acc, node->children[i]->ival, &acc)) { overflow = 1; break; }
                }
                if (!overflow) {
                    int ci = chunk_add_const(c, INT_VAL(acc));
                    if (ci >= 0) chunk_emit(c, OP_CONST, ci);
                    return;
                }
                /* overflow → leave to runtime */
            } else if (all_const && any_inexact) {
                double result = 0;
                int folded = 0;
                if (is_add) {
                    result = 0;
                    for (int i = 1; i < node->n_children; i++) result += node->children[i]->numval;
                    folded = 1;
                } else if (is_sub && node->n_children >= 2) {
                    result = node->children[1]->numval;
                    for (int i = 2; i < node->n_children; i++) result -= node->children[i]->numval;
                    folded = 1;
                } else if (is_mul) {
                    result = 1;
                    for (int i = 1; i < node->n_children; i++) result *= node->children[i]->numval;
                    folded = 1;
                }
                /* NOTE: `/` is deliberately NOT folded here. Folding it at
                 * compile time collapsed exact/exact division to an inexact
                 * float ((/ 1 3) -> 0.333…), and there is no exactness flag on
                 * N_NUMBER to tell 6 from 6.0. Leaving division to the runtime
                 * lets it produce an exact rational (or int), or a float, based
                 * on the actual operand types. */
                if (folded) {
                    /* At least one operand was written in inexact syntax, so
                     * the folded constant is INEXACT — unconditionally.  The
                     * old value-shape test emitted INT_VAL whenever the result
                     * was integral, which is how (- 2.0 1.0) reached the
                     * runtime as the exact 1 and made (/ 1 3) exact; it also
                     * flattened a folded -0.0 to the exact 0. */
                    int ci = chunk_add_const(c, FLOAT_VAL(result));
                    if (ci >= 0) chunk_emit(c, OP_CONST, ci);
                    return;
                }
            }
            /* all_const but neither all-exact-int64 nor any-inexact: the
             * operands are exact literals this fold cannot represent (an
             * integer literal wider than int64).  Folding them through a
             * double would silently make an exact result inexact, so leave
             * them to the runtime, whose ops promote to the bignum domain. */
        }
    }

    /* (+ a b ...), (- a b), (* a b ...), (/ a b)
     *
     * The reduce loops keep exactly one accumulator value on the stack while
     * the next operand is compiled. That accumulator must be tracked as an
     * anonymous local so a binding form in a later operand doesn't alias its
     * slot (sibling-let corruption); see compile_operands_tracked(). */
    if (is_sym(head, "+")) {
        int saved = c->n_locals;
        compile_expr(c, node->children[1], 0);
        for (int i = 2; i < node->n_children; i++) {
            add_operand_local(c);                    /* accumulator on stack */
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_ADD, 0);
            c->n_locals = saved;                            /* ADD collapsed acc+operand → 1 */
        }
        return;
    }
    if (is_sym(head, "-")) {
        if (node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NEG, 0); return; }
        int saved = c->n_locals;
        compile_expr(c, node->children[1], 0);
        for (int i = 2; i < node->n_children; i++) {
            add_operand_local(c);
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_SUB, 0);
            c->n_locals = saved;
        }
        return;
    }
    if (is_sym(head, "*")) {
        int saved = c->n_locals;
        compile_expr(c, node->children[1], 0);
        for (int i = 2; i < node->n_children; i++) {
            add_operand_local(c);
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_MUL, 0);
            c->n_locals = saved;
        }
        return;
    }
    if (is_sym(head, "/")) {
        int saved = c->n_locals;
        if (node->n_children == 2) {
            /* Scheme's unary division is the reciprocal. Keep it on the same
             * numeric opcode path as binary division so exact operands remain
             * exact and inexact operands retain IEEE behavior. Compile the
             * sole operand once; the constant numerator has no effects. */
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(1)));
            add_operand_local(c);
            compile_expr(c, node->children[1], 0);
            chunk_emit(c, OP_DIV, 0);
            c->n_locals = saved;
            return;
        }
        compile_expr(c, node->children[1], 0);
        for (int i = 2; i < node->n_children; i++) {
            add_operand_local(c);
            compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_DIV, 0);
            c->n_locals = saved;
        }
        return;
    }

    /* Comparisons — push proper booleans */
    if (is_sym(head, "=") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_EQ, 0); return; }
    if (is_sym(head, "<") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_LT, 0); return; }
    if (is_sym(head, ">") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_GT, 0); return; }
    if (is_sym(head, "<=") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_LE, 0); return; }
    if (is_sym(head, ">=") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_GE, 0); return; }
    if (is_sym(head, "not") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NOT, 0); return; }
    if (is_sym(head, "zero?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0))); chunk_emit(c, OP_EQ, 0); return; }
    /* Core type predicates — always available as opcodes (not closures) */
    if (is_sym(head, "null?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NULL_P, 0); return; }
    if (is_sym(head, "pair?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_PAIR_P, 0); return; }
    if (is_sym(head, "number?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NUM_P, 0); return; }
    if (is_sym(head, "string?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_STR_P, 0); return; }
    if (is_sym(head, "boolean?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_BOOL_P, 0); return; }
    if (is_sym(head, "procedure?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_PROC_P, 0); return; }
    if (is_sym(head, "vector?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_VEC_P, 0); return; }

    /* display is a core opcode — always available, not a closure.
     * OP_PRINT pops the value. We push NIL as the return value so
     * the stack accounting is correct in begin/sequence contexts. */
    if (is_sym(head, "display") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_PRINT, 0);
        chunk_emit(c, OP_VOID, 0);  /* push unspecified return value */
        return;
    }
    /* (display value port) — the explicit-port form. Without this, `display`
     * has no 2-argument shape at all: the arity-1 case above only matches
     * n_children==2, so a 2-argument call fell through to the arity-1
     * BUILTINS preamble closure invoked with an extra argument -- an arity
     * mismatch that silently wrote to stdout instead of `port` and left the
     * evaluation stack one slot off, corrupting anything the call result fed
     * into. Native 2226 (_display2) is vm_write_value_port() with
     * write_syntax=0 -- the same routine _write2/618 already uses, just
     * without quotes/bars -- so both forms share one port-writing
     * implementation. Operand order matches _write2: value pushed first,
     * then port, so native pops port then value. */
    if (is_sym(head, "display") && node->n_children == 3) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_NATIVE_CALL, 2226);
        return;
    }
    /* R7RS character I/O accepts an optional explicit port. Keep the
     * first-class builtin's one-argument shape, while lowering direct calls
     * to the port-aware native IDs so `(write-char c p)` cannot be rejected
     * by the one-argument preamble closure or fall back to stdout. */
    if (is_sym(head, "read-char") &&
        (node->n_children == 1 || node->n_children == 2)) {
        if (node->n_children == 2) compile_expr(c, node->children[1], 0);
        else chunk_emit(c, OP_NIL, 0);
        chunk_emit(c, OP_NATIVE_CALL, 583);
        return;
    }
    if (is_sym(head, "write-char") &&
        (node->n_children == 2 || node->n_children == 3)) {
        compile_expr(c, node->children[1], 0);
        if (node->n_children == 3) {
            compile_expr(c, node->children[2], 0);
            chunk_emit(c, OP_NATIVE_CALL, 584);
        } else {
            chunk_emit(c, OP_NATIVE_CALL, 586);
        }
        return;
    }
    /* Type predicates that need VM opcodes (not closures — these check types at opcode level) */
    /* SW-31: integer? is NOT number?. Aliasing it to OP_NUM_P made
     * (integer? 5.5) answer #t and (integer? <bignum>) answer #f. It lowers to
     * its own native (1717) which asks whether the value has no fractional
     * part, across the whole tower. */
    if (is_sym(head, "integer?") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NATIVE_CALL, 1717); return; }

    /* abs and modulo are opcodes, not native calls — keep as special cases.
     * NOTE: remainder must NOT map to OP_MOD. OP_MOD implements R7RS `modulo`
     * (floor semantics, sign of divisor); `remainder` needs truncating
     * semantics (sign of dividend). It resolves through the native table
     * (id 37) like `quotient` (id 38), which computes ia%ib correctly. */
    if (is_sym(head, "abs") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_ABS, 0); return; }
    if (is_sym(head, "modulo") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_MOD, 0); return; }
    if (is_sym(head, "floor-remainder") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 36); return; }
    if (is_sym(head, "remainder") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 37); return; }
    if (is_sym(head, "truncate-remainder") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 37); return; }
    if (is_sym(head, "quotient") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 38); return; }
    if (is_sym(head, "truncate-quotient") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 38); return; }
    if (is_sym(head, "floor-quotient") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_NATIVE_CALL, 39); return; }

    /* All other builtins (sin, cos, sqrt, even?, odd?, floor, ceiling, round, expt, min, max,
     * positive?, negative?, number->string, string-append, string=?, newline, length, etc.)
     * are first-class closures defined in the preamble. They resolve via normal variable lookup
     * and are called via the standard CALL mechanism. No special-casing needed. */

    /* R7RS vector constructor / reader literal. A rectangular numeric reader
     * literal is both a vector and a tensor natively. Keep VAL_VECTOR so
     * vector? and vector consumers work, and carry the tensor classification
     * only on that reader-origin value. */
    if (is_sym(head, "vector")) {
        int n_elems = node->n_children - 1;
        int tensor_literal = node->is_vector && vm_numeric_reader_vector(node);
        /* OP_VEC_CREATE consumes its elements off the operand stack, so the
         * direct form needs n_elems stack slots — which made a literal's member
         * count a function of ESHKOL_VM_STACK_SIZE (a #(...) of a few thousand
         * numbers died with "STACK OVERFLOW" partway through pushing it).
         * A literal's size must be governed by the literal, so past a
         * threshold the vector is allocated once and filled slot by slot at
         * CONSTANT stack depth: the element count is then bounded only by the
         * growable code and constant arrays, not by the operand stack. */
        if (n_elems > VM_VEC_LITERAL_STACK_CHUNK) {
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(n_elems)));
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            chunk_emit(c, OP_NATIVE_CALL, 218);   /* make-vector(n, fill) */
            int saved_locals = c->n_locals;
            add_temporary_local(c, "__vec_literal__");
            for (int i = 1; i < node->n_children; i++) {
                chunk_emit(c, OP_DUP, 0);                                   /* vec */
                chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i - 1)));/* idx */
                int elem_locals = c->n_locals;
                add_temporary_local(c, "__vec_literal_idx__");
                compile_expr(c, node->children[i], 0);                      /* val */
                c->n_locals = elem_locals;
                /* Operand 1 marks only the final store for large reader
                 * tensor literals; ordinary vector-set! remains operand 0. */
                int mark_tensor_literal = tensor_literal && i == node->n_children - 1;
                chunk_emit(c, OP_VEC_SET, mark_tensor_literal ? 1 : 0);
                /* pops val, idx, vec; pushes nil */
                chunk_emit(c, OP_POP, 0);       /* drop the nil */
            }
            c->n_locals = saved_locals;
            return;
        }
        /* Each pushed element is an operand a later element's binder must not
         * reuse (SW-189), so the pushes are tracked. */
        int s = c->n_locals;
        compile_operands_tracked(c, node, 1, node->n_children - 1);
        c->n_locals = s;
        /* Negative counts encode reader numeric tensors as -(count + 1); an
         * ordinary vector keeps the original nonnegative bytecode operand. */
        chunk_emit(c, OP_VEC_CREATE, tensor_literal ? -(n_elems + 1) : n_elems);
        return;
    }
    if (is_sym(head, "make-vector") && node->n_children >= 2) {
        /* (make-vector n) or (make-vector n fill) — emit via NATIVE or direct */
        int s = c->n_locals;
        compile_expr(c, node->children[1], 0);
        if (node->n_children >= 3) { add_operand_local(c); compile_expr(c, node->children[2], 0); c->n_locals = s; }
        else chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
        /* make-vector: n and fill are on stack, dispatch to runtime native */
        chunk_emit(c, OP_NATIVE_CALL, 218);
        return;
    }
    if (is_sym(head, "vector-ref") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_VEC_REF, 0); return; }
    if (is_sym(head, "vector-set!") && node->n_children == 4) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 3); c->n_locals = s; chunk_emit(c, OP_VEC_SET, 0); return; }
    if (is_sym(head, "vector-length") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_VEC_LEN, 0); return; }

    /* Mutation */
    if (is_sym(head, "set-car!") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_SET_CAR, 0); return; }
    if (is_sym(head, "set-cdr!") && node->n_children == 3) { int s = c->n_locals; compile_operands_tracked(c, node, 1, 2); c->n_locals = s; chunk_emit(c, OP_SET_CDR, 0); return; }

    /* String operations via opcodes (these ARE opcodes, not native calls) */
    if (is_sym(head, "string-length") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_STR_LEN, 0);
        return;
    }
    if (is_sym(head, "string-ref") && node->n_children == 3) {
        int s = c->n_locals;
        compile_operands_tracked(c, node, 1, 2);
        c->n_locals = s;
        chunk_emit(c, OP_STR_REF, 0);
        return;
    }
    /* Rational literal: (exact-rational num denom) — generated by parser for 1/3 syntax */
    if (is_sym(head, "exact-rational") && node->n_children == 3) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_NATIVE_CALL, 330);
        return;
    }
    /* substring, string->number, string-upcase, string-downcase, string-copy,
     * string-fill!: all in BUILTINS table — go through normal variable lookup.
     * string-length and string-ref use dedicated opcodes (OP_STR_LEN, OP_STR_REF)
     * above and are kept for performance. */

    /* Compound list accessors: cadr, cdar, cddr, caar */
    if (is_sym(head, "cadr") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0);
        return;
    }
    if (is_sym(head, "cdar") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0);
        return;
    }
    if (is_sym(head, "cddr") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0);
        return;
    }
    if (is_sym(head, "caar") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0);
        return;
    }
    if (is_sym(head, "caddr") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0);
        return;
    }
    /* Remaining 3-level cXXXr forms */
    if (is_sym(head, "caaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "caadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cadar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cdaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cddar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdddr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    /* 4-level cXXXXr forms (16 total) */
    if (is_sym(head, "caaaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "caaadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "caadar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "caaddr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cadaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cadadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "caddar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cadddr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cdaaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdaadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdadar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdaddr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cddaar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cddadr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cdddar") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "cddddr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); return; }
    /* first through fifth */
    if (is_sym(head, "first") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "second") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "third") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "fourth") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "fifth") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CDR, 0); chunk_emit(c, OP_CAR, 0); return; }

    /* (cond (test1 expr1) (test2 expr2) ... (else exprN)) */
    if (is_sym(head, "cond") && node->n_children >= 2) { compile_form_cond(c, node, tail); return; }

    if (is_sym(head, "match") && node->n_children >= 2) {
        compile_form_match(c, node, tail);
        return;
    }

    /* (case expr ((val ...) body ...) ... (else body ...))
     * Compiles as: evaluate key, then for each clause: DUP key, test each val,
     * if any matches jump to body, else next clause. */
    if (is_sym(head, "case") && node->n_children >= 3) { compile_form_case(c, node, tail); return; }

    /* (when test body...) — one-armed if */
    if (is_sym(head, "when") && node->n_children >= 3) {
        compile_expr(c, node->children[1], 0);
        int jf = placeholder(c);
        for (int i = 2; i < node->n_children; i++) {
            int last = i == node->n_children - 1;
            compile_expr(c, node->children[i], tail && last);
            if (!last && !vm_is_definition_form(node->children[i])) chunk_emit(c, OP_POP, 0);
        }
        int jend = placeholder(c);
        patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
        chunk_emit(c, OP_VOID, 0);
        patch(c, jend, OP_JUMP, c->code_len);
        return;
    }

    /* (unless test body...) — negated when */
    if (is_sym(head, "unless") && node->n_children >= 3) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NOT, 0);
        int jf = placeholder(c);
        for (int i = 2; i < node->n_children; i++) {
            int last = i == node->n_children - 1;
            compile_expr(c, node->children[i], tail && last);
            if (!last && !vm_is_definition_form(node->children[i])) chunk_emit(c, OP_POP, 0);
        }
        int jend = placeholder(c);
        patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
        chunk_emit(c, OP_VOID, 0);
        patch(c, jend, OP_JUMP, c->code_len);
        return;
    }

    /* (require module.name) — load and compile the module */
    if (is_sym(head, "load") && node->n_children == 2 &&
        node->children[1]->type == N_STRING) {
        compile_form_load(c, node, tail);
        return;
    }
    if (is_sym(head, "require")) { compile_form_require(c, node, tail); return; }
    /* (define-library (name …) <declaration> …) — R7RS-small 5.6.1 */
    if (is_sym(head, "define-library") && node->n_children >= 2 &&
        node->children[1]->type == N_LIST) {
        compile_form_define_library(c, node, tail); return;
    }
    /* (import <import-set> …) — resolves against this unit's libraries first */
    if (is_sym(head, "import") && node->n_children >= 2) {
        compile_form_import(c, node, tail); return;
    }
    /* (provide name ...) / (export name ...) — no-op: all symbols are visible.
     * The OP_NIL is not decorative: the top-level and body compilers POP after
     * any form that bound nothing, so returning without pushing would make
     * that POP discard a live value and shift every later binding down a slot
     * (the same corruption compile_form_require() guards against). */
    if (is_sym(head, "provide") || is_sym(head, "export")) {
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    /* (define-syntax name (syntax-rules (literals...) (pattern template) ...))
     *
     * The OP_NIL is not decorative — same discipline as (provide)/(export)
     * directly above.  define-syntax binds no runtime local, and every
     * top-level and body driver POPs after a form that bound nothing, so
     * returning without pushing makes that POP discard a LIVE value and
     * shift every later local down one slot.  That was the real mechanism
     * behind SW-30's VM column: the template's `let` wrote slot k while the
     * body read slot k+1, so (hyg 1) printed 1 instead of 101 and the user's
     * same-named top-level variable read back as (). */
    if (is_sym(head, "define-syntax") && node->n_children >= 3) {
        if (!vm_macro_define_syntax((const MacroNode*)node)) {
            vm_compile_error("invalid macro definition", "define-syntax");
            return;
        }
        vm_macro_capture_definition(&g_macros[g_n_macros - 1], c);
        vm_macro_seal(&g_macros[g_n_macros - 1]);
        chunk_emit(c, OP_NIL, 0);
        return;
    }

    /* (define-record-type name (constructor field...) pred (field accessor [mutator]) ...) */
    if (is_sym(head, "define-record-type") && node->n_children >= 4) { compile_form_define_record_type(c, node, tail); return; }

    /* (make-parameter default [converter]) — this is a VM special lowering
     * because the builtin preamble is fixed-arity while R7RS permits the
     * optional converter.  Native 700 applies that converter to the default
     * and keeps it for every later parameterize binding. */
    if (is_sym(head, "make-parameter") &&
        (node->n_children == 2 || node->n_children == 3)) {
        compile_expr(c, node->children[1], 0);
        if (node->n_children == 3) {
            int saved_locals = c->n_locals;
            add_operand_local(c);
            compile_expr(c, node->children[2], 0);
            c->n_locals = saved_locals;
        } else {
            chunk_emit(c, OP_NIL, 0);
        }
        chunk_emit(c, OP_NATIVE_CALL, 700);
        return;
    }

    /* (parameterize ((param1 val1) (param2 val2) ...) body ...) */
    if (is_sym(head, "parameterize") && node->n_children >= 3) { compile_form_parameterize(c, node, tail); return; }

    /* (let-values (((x y ...) producer) ...) body ...) */
    if (is_sym(head, "let-values") && node->n_children >= 3) { compile_form_let_values(c, node, tail, 0); return; }
    if (is_sym(head, "let*-values") && node->n_children >= 3) { compile_form_let_values(c, node, tail, 1); return; }

    /* (with-exception-handler handler thunk) — call thunk with handler installed.
     * Uses OP_GET_EXN to access exception from VM register. */
    if (is_sym(head, "with-exception-handler") && node->n_children == 3) { compile_form_with_exception_handler(c, node, tail); return; }

    /* (call/cc proc) or (call-with-current-continuation proc) */
    if ((is_sym(head, "call/cc") || is_sym(head, "call-with-current-continuation")) && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_CALLCC, 0);
        return;
    }

    /* (raise expr) — throw exception */
    if (is_sym(head, "raise") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 130); /* native raise */
        return;
    }

    /* (raise-continuable expr) — call the current with-exception-handler's
     * procedure in place and return its value (R7RS 6.11); a guard or no
     * handler gets it as `raise` would. Native 2245 leaves
     * [token handler obj] (or raises), CALL 1 runs the handler, native 2246
     * clears the frame's running mark and leaves the handler's value. */
    if (is_sym(head, "raise-continuable") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 2245);
        chunk_emit(c, OP_CALL, 1);
        chunk_emit(c, OP_NATIVE_CALL, 2246);
        return;
    }

    /* (guard (var (test handler) ...) body ...) — exception handler
     * R7RS: (guard (exn ((test) handler) ...) body ...)
     * Compiled as:
     *   PUSH_HANDLER handler_addr
     *   <body>
     *   POP_HANDLER
     *   JUMP end
     * handler_addr:          ; exception value on TOS
     *   SET_LOCAL exn_slot   ; bind exception to var
     *   <cond-like clause dispatch>
     * end:
     */
    if (is_sym(head, "guard") && node->n_children >= 3) { compile_form_guard(c, node, tail); return; }

    /* (apply f args-list) — call f with list as arguments */
    if (is_sym(head, "apply") && node->n_children == 3) {
        /* Handled via NATIVE_CALL 70 which unpacks the list at runtime */
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0); /* push f */
        add_operand_local(c);
        compile_expr(c, node->children[2], 0); /* push args list */
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_NATIVE_CALL, 70); /* apply: takes f and args-list from stack */
        return;
    }

    /* Private intrinsic paired with case-lambda's generated call sites. */
    if (is_sym(head, "__vm_case_lambda_apply_internal__") &&
        node->n_children == 3) {
        int saved = c->n_locals;
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        c->n_locals = saved;
        chunk_emit(c, OP_NATIVE_CALL, 70);
        return;
    }

    /* (values expr1 expr2 ...) — multiple return values.
     * Simplified: pack into a vector. Single value = return as-is. */
    if (is_sym(head, "values") && node->n_children >= 1) {
        if (node->n_children == 2) {
            compile_expr(c, node->children[1], tail);
        } else {
            for (int i = 1; i < node->n_children; i++)
                compile_expr(c, node->children[i], 0);
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(node->n_children - 1)));
            chunk_emit(c, OP_NATIVE_CALL, 650);
        }
        return;
    }

    /* (call-with-values producer consumer)
     * Call producer(), then unpack its result and call consumer with the values.
     * If result is a vector (from multi-value `values`), unpack it.
     * Otherwise, call consumer with the single result. */
    if (is_sym(head, "call-with-values") && node->n_children == 3) {
        int __opnd_s = c->n_locals;
        compile_expr(c, node->children[1], 0); /* push producer */
        chunk_emit(c, OP_CALL, 0);              /* call producer() → result */
        add_operand_local(c);                   /* result is live on stack */
        compile_expr(c, node->children[2], 0); /* push consumer */
        c->n_locals = __opnd_s;
        /* Stack: [result, consumer]. Use apply to unpack. */
        /* Native 251: call-with-values-apply(result, consumer) */
        chunk_emit(c, OP_NATIVE_CALL, 251);
        return;
    }

    /* (dynamic-wind before thunk after)
     * R7RS: call before(), register after on wind stack, call thunk(),
     * pop wind stack, call after(). If a continuation escapes through
     * this dynamic-wind, the after thunk is called during unwinding. */
    if (is_sym(head, "dynamic-wind") && node->n_children == 4) { compile_form_dynamic_wind(c, node); return; }

    /* (delay expr) → create a promise: #(#f <thunk>)
     * The thunk is a nullary closure wrapping expr. */
    if ((is_sym(head, "delay") || is_sym(head, "delay-force")) &&
        node->n_children == 2) {
        compile_form_delay(c, node, tail);
        return;
    }

    /* ADR-0047: (certify (f arg ...)) → (certify-call "f" f (list arg ...)),
     * the same rewrite the native parser performs. The synthetic nodes
     * borrow f and the arguments from the source tree. */
    if (is_sym(head, "certify")) {
        Node* call = node->n_children == 2 ? node->children[1] : NULL;
        if (!call || call->type != N_LIST || call->is_vector || call->n_children < 1 ||
            call->children[0]->type != N_SYMBOL || call->children[0]->is_verbatim) {
            vm_compile_error("certify expects one call (f arg ...) whose operator is a name", NULL);
            return;
        }
        VmCaseBuilder b = {0};
        Node* outer = vm_case_new_node(&b, N_LIST);
        Node* lst = vm_case_new_node(&b, N_LIST);
        Node* name = make_string_node(call->children[0]->symbol);
        if (!outer || !lst || !name) {
            free_node(name);
            vm_case_free_builder(&b);
            vm_compile_error("unable to allocate the certify expansion", NULL);
            return;
        }
        add_child(outer, vm_case_symbol(&b, "certify-call"));
        add_child(outer, name);
        add_child(outer, call->children[0]);
        add_child(lst, vm_case_symbol(&b, "list"));
        for (int i = 1; i < call->n_children; ++i) add_child(lst, call->children[i]);
        add_child(outer, lst);
        compile_expr(c, outer, tail);
        free_node(name);
        vm_case_free_builder(&b);
        return;
    }

    /* (force promise) → force a promise (evaluate thunk if not yet forced) */
    if (is_sym(head, "force") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0); /* push promise */
        chunk_emit(c, OP_NATIVE_CALL, 132);     /* native force */
        return;
    }

    /* (parallel-execute thunk ...) → build a thunk list for native 624.
     * The builtin table only supports fixed arities; keep this variadic form
     * as a compiler surface while native 624 handles scheduling/fallbacks. */
    if (is_sym(head, "parallel-execute") && node->n_children >= 1) {
        vm_compile_operand_list(c, node, 1);
        chunk_emit(c, OP_NATIVE_CALL, 624);
        return;
    }

    /* (make-promise val) / (promise? x) */
    if (is_sym(head, "make-promise") && node->n_children == 2) {
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(1)));
        chunk_emit(c, OP_NIL, 0);
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_DUP, 0);
        chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_PROMISE_P);
        int wrap_value = placeholder(c);
        chunk_emit(c, OP_POPN, 2);  /* Keep the original promise above the two unused slots. */
        int done = placeholder(c);
        patch(c, wrap_value, OP_JUMP_IF_FALSE, c->code_len);
        chunk_emit(c, OP_VEC_CREATE, 3);
        chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_PROMISE_CREATE);
        patch(c, done, OP_JUMP, c->code_len);
        return;
    }
    if (is_sym(head, "promise?") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_PROMISE_P);
        return;
    }

    /* atan, string-append, max, min: variadic wrappers defined in prelude;
     * they go through normal variable lookup — no compiler special-casing needed */

    /* case-lambda: dispatch on argument count */
    if (is_sym(head, "case-lambda") && node->n_children >= 2) {
        /* Make one variadic closure and dispatch in source order. Private
         * length/apply/comparison forms compile to fixed native operations,
         * so user bindings cannot capture the dispatch helpers. */
        static unsigned long case_lambda_serial = 0;
        VmCaseBuilder builder = {0};
        Node* outer = vm_case_new_node(&builder, N_LIST);
        Node* lambda_sym = vm_case_symbol(&builder, "lambda");
        add_child(outer, lambda_sym);
        Node* args = vm_case_new_node(&builder, N_SYMBOL);
        do {
            char args_name[64];
            snprintf(args_name, sizeof(args_name), "__vm_case_lambda_args_%lu",
                     ++case_lambda_serial);
            macro_node_set_symbol(args, args_name);
        } while (vm_case_name_conflicts(c, node, args->symbol));
        add_child(outer, args);

        Node* dispatch = NULL;
        /* Calling the first clause is the arity-error path if no clause
         * matches. Its closure performs the standard VM arity check. */
        Node* first = node->children[1];
        if (first->type != N_LIST || first->n_children < 2) {
            vm_compile_error("malformed case-lambda clause", NULL);
            vm_case_free_builder(&builder);
            return;
        }
        dispatch = vm_case_clause_apply(&builder, first, args);
        for (int i = node->n_children - 1; i >= 1; --i) {
            Node* clause = node->children[i];
            if (clause->type != N_LIST || clause->n_children < 2) {
                vm_compile_error("malformed case-lambda clause", NULL);
                vm_case_free_builder(&builder);
                return;
            }
            int fixed = 0, rest = 0;
            Node* params = clause->children[0];
            if (params->type == N_SYMBOL) rest = 1;
            else if (params->type == N_LIST) {
                fixed = params->n_children;
                for (int p = 0; p < params->n_children; ++p) {
                    if (params->children[p]->type == N_SYMBOL &&
                        !params->children[p]->is_verbatim &&
                        eshkol_syntax_base_is(params->children[p]->symbol, ".")) {
                        fixed = p; rest = 1; break;
                    }
                }
            } else {
                vm_compile_error("malformed case-lambda formals", NULL);
                vm_case_free_builder(&builder);
                return;
            }
            Node* test = vm_case_new_node(&builder, N_LIST);
            Node* cmp = vm_case_new_node(&builder, N_SYMBOL);
            macro_node_set_symbol(cmp,
                    rest ? "__vm_case_lambda_min_arity_internal__"
                         : "__vm_case_lambda_exact_arity_internal__");
            add_child(test, cmp);
            Node* len = vm_case_new_node(&builder, N_LIST);
            Node* len_sym = vm_case_new_node(&builder, N_SYMBOL);
            macro_node_set_symbol(len_sym, "__vm_case_lambda_length_internal__");
            add_child(len, len_sym);
            add_child(len, args);
            add_child(test, len);
            Node* n = vm_case_new_node(&builder, N_NUMBER);
            n->is_int = 1; n->ival = fixed; n->numval = (double)fixed;
            add_child(test, n);
            Node* iff = vm_case_new_node(&builder, N_LIST);
            Node* ifsym = vm_case_new_node(&builder, N_SYMBOL);
            macro_node_set_symbol(ifsym, "if");
            add_child(iff, ifsym);
            add_child(iff, test);
            add_child(iff, vm_case_clause_apply(&builder, clause, args));
            add_child(iff, dispatch);
            dispatch = iff;
        }
        add_child(outer, dispatch);
        compile_expr(c, outer, tail);
        vm_case_free_builder(&builder);
        return;
    }

    /* Private intrinsic used only by the case-lambda lowering above. */
    if (is_sym(head, "__vm_case_lambda_length_internal__") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_NATIVE_CALL, 71);
        return;
    }
    if ((is_sym(head, "__vm_case_lambda_exact_arity_internal__") ||
         is_sym(head, "__vm_case_lambda_min_arity_internal__")) &&
        node->n_children == 3) {
        /* The comparison consumes both operands. They contribute no lexical
         * slots to the enclosing clause dispatcher. */
        int before_operands = c->n_locals;
        compile_operands_tracked(c, node, 1, 2);
        c->n_locals = before_operands;
        /* Don't resolve Scheme `=`/`>=` here: case-lambda dispatch must stay
         * independent of lexical bindings with those names. */
        chunk_emit(c, is_sym(head, "__vm_case_lambda_exact_arity_internal__")
                          ? OP_EQ : OP_GE, 0);
        return;
    }

    /* memq, memv, assv, string-fill!, string-copy, eq?, eqv?, equal?, quotient:
     * all in BUILTINS table — go through normal variable lookup */

    /* Pair operations */
    if (is_sym(head, "cons") && node->n_children == 3) {
        /* Operands evaluate left to right, as on native. OP_CONS takes the
         * car from TOS and the cdr below it, so the car is re-read last. */
        int s = c->n_locals;
        compile_expr(c, node->children[1], 0);
        int car_slot = add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        add_operand_local(c);
        chunk_emit(c, OP_GET_LOCAL, car_slot);
        chunk_emit(c, OP_CONS, 0);
        chunk_emit(c, OP_POPN, 1);
        c->n_locals = s;
        return;
    }
    if (is_sym(head, "car") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CAR, 0); return; }
    if (is_sym(head, "cdr") && node->n_children == 2) { compile_expr(c, node->children[1], 0); chunk_emit(c, OP_CDR, 0); return; }
    if (is_sym(head, "list")) {
        vm_compile_operand_list(c, node, 1);
        return;
    }

    /* (display expr) */
    if (is_sym(head, "display") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_PRINT, 0);
        return;
    }

    /* (if cond then else) */
    if (is_sym(head, "if") && node->n_children >= 3) {
        compile_expr(c, node->children[1], 0);
        int jf = placeholder(c);
        compile_expr(c, node->children[2], tail);
        if (node->n_children >= 4) {
            int jend = placeholder(c);
            patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
            compile_expr(c, node->children[3], tail);
            patch(c, jend, OP_JUMP, c->code_len);
        } else {
            /* One-armed `if`: the false path must still leave a value. Every
             * consumer of an expression's result assumes exactly one — the
             * `begin` sequencer, the operand-tracking helpers, and the
             * top-level driver, all of which emit an unconditional OP_POP.
             * Falling straight through to the merge point pushed nothing, so
             * that POP removed a slot the expression never pushed, leaving sp
             * one below the live top. Nothing faulted: reads go by absolute
             * slot index, so the damage only surfaced when the next push
             * overwrote the top-level binding sitting just above sp, silently
             * replacing a live variable with an unrelated value. */
            int jend = placeholder(c);
            patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
            chunk_emit(c, OP_VOID, 0);
            patch(c, jend, OP_JUMP, c->code_len);
        }
        return;
    }

    /* (begin e1 e2 ...) */
    if (is_sym(head, "begin")) {
        if (vm_at_top_level(c) && node->n_children > 1) {
            int locals_before = c->n_locals;
            vm_compile_toplevel_sequence(c, node, 1);
            vm_end_toplevel_sequence(c, locals_before);
            return;
        }
        /* R7RS 4.2.3: a `begin` in a body splices its forms into that body,
         * so a `define` inside one is an internal definition of the
         * enclosing scope. Its value IS its binding's stack slot, which the
         * enclosing scope retires; popping it here left the compiler's slot
         * count one above the runtime stack for the rest of the scope
         * ("OP_GLOBAL_MARK out of bounds" at the next top-level form). */
        for (int i = 1; i < node->n_children; i++) {
            const int is_last = (i == node->n_children - 1);
            compile_expr(c, node->children[i], is_last ? tail : 0);
            if (vm_is_definition_form(node->children[i])) {
                if (is_last) chunk_emit(c, OP_VOID, 0);
            } else if (!is_last) {
                chunk_emit(c, OP_POP, 0);
            }
        }
        return;
    }

    /* (let ((var val) ...) body) */
    /* Named let: (let name ((var init) ...) body ...)
     * Compiles as: (letrec ((name (lambda (vars...) body...))) (name inits...)) */
    if (is_sym(head, "let") && node->n_children >= 4
        && node->children[1]->type == N_SYMBOL
        && node->children[2]->type == N_LIST) {
        char* loop_name = node->children[1]->symbol;
        Node* bindings = node->children[2];
        int saved_locals = c->n_locals;
        c->scope_depth++;

        /* Compile as letrec with a single binding: the loop function */
        /* Push NIL placeholder for the loop function */
        chunk_emit(c, OP_NIL, 0);
        int loop_slot = add_local(c, loop_name);

        /* Compile the loop function body */
        FuncChunk func; chunk_init_arrays(&func);
        func.enclosing = c;
        func.param_count = bindings->n_children;
        for (int i = 0; i < bindings->n_children; i++) {
            Node* b = bindings->children[i];
            if (b->type == N_LIST && b->n_children >= 1)
                add_local(&func, b->children[0]->symbol);
        }
        /* Named-let parameters are lexical bindings too.  Assignment
         * conversion must happen before compiling the body, otherwise a
         * continuation or a nested closure sees a by-value loop parameter. */
        {
            int n_body = 0;
            Node** body_nodes = vm_collect_body_nodes(node, 3, &n_body);
            vm_box_mutable_captured_params(&func, body_nodes, n_body);
            free(body_nodes);
        }
        for (int i = 3; i < node->n_children; i++) {
            int is_last = (i == node->n_children - 1);
            compile_expr(&func, node->children[i], is_last);
            if (!is_last && !vm_is_definition_form(node->children[i]))
                chunk_emit(&func, OP_POP, 0);
        }
        chunk_emit(&func, OP_RETURN, 0);

        /* Inline function code */
        int* const_map_nl = vm_alloc_const_map(func.n_constants);
        if (!const_map_nl) {
            vm_compile_error("unable to allocate closure constant map", NULL);
            chunk_free_arrays(&func);
            return;
        }
        for (int i = 0; i < func.n_constants; i++)
            const_map_nl[i] = chunk_add_const(c, func.constants[i]);
        int cfunc = chunk_add_const(c, INT_VAL(0));
        int jover = placeholder(c);
        int func_pc = c->code_len;
        /* The loop procedure is a first-class procedure of exactly as many
         * arguments as the named let has bindings; operators that dispatch
         * on arity (gradient, jacobian, hessian) read it from here. */
        c->constants[cfunc].as.i = VM_PACK_FUNC_ARITY(func_pc, func.param_count);

        /* Adjust nested CLOSURE PC constants: any lambda compiled inside the loop
         * body has its func_pc stored as a constant in func's constant pool. When we
         * inline func into c, those PC values must be offset by func_pc (same fix that
         * compile_form_lambda_2 applies at lines 1313-1319). */
        for (int i = 0; i < func.code_len; i++) {
            if (func.code[i].op == OP_CLOSURE || func.code[i].op == OP_CLOSURE_LONG) {
                int ci = vm_closure_const_index(func.code[i]);
                int parent_ci = const_map_nl[ci];
                c->constants[parent_ci].as.i += func_pc;
            }
        }

        for (int i = 0; i < func.code_len; i++) {
            Instr fi = func.code[i];
            if (fi.op == OP_CONST) fi.operand = const_map_nl[fi.operand];
            if (fi.op == OP_JUMP || fi.op == OP_JUMP_IF_FALSE || fi.op == OP_LOOP || fi.op == OP_PUSH_HANDLER)
                fi.operand += func_pc;
            if (fi.op == OP_CLOSURE || fi.op == OP_CLOSURE_LONG)
                vm_remap_closure_constant(&fi, const_map_nl);
            chunk_emit_instr(c, fi);
        }
        patch(c, jover, OP_JUMP, c->code_len);

        /* Create closure with self-reference upvalue */
        int n_upvals = func.n_upvalues;
        int self_uv_idx = -1;
        for (int i = 0; i < n_upvals; i++) {
            if (strcmp(func.upvalues[i].name, loop_name) == 0) {
                chunk_emit(c, OP_NIL, 0);
                self_uv_idx = func.upvalues[i].index;
            } else {
                chunk_emit(c, func.upvalues[i].is_local ? OP_GET_LOCAL : OP_GET_UPVALUE,
                           func.upvalues[i].enclosing_slot);
            }
        }
        chunk_emit_closure(c, cfunc, n_upvals);
        if (self_uv_idx >= 0) chunk_emit(c, OP_CLOSE_UPVALUE, self_uv_idx);

        /* Finish the lambda lowering: convert captured upvalues to open
         * (by-reference) slots exactly as compile_form_lambda_2() and
         * compile_form_define() do for their closures.  Without this the loop
         * closure holds by-VALUE copies, so a `set!` of an enclosing variable
         * from the loop body writes the copy and the write vanishes when the
         * loop returns.  Top level: native 151 opens a direct reference to the
         * (permanent) top-level frame slot.  Nested: native 252 relays the
         * enclosing closure's own open slot, which is the only reference that
         * stays valid once this frame is gone.
         *
         * Unlike a general lambda (compile_form_lambda_2, which must not open
         * slots into a frame its closure can outlive), a named let's closure is
         * called synchronously and discarded before the enclosing frame
         * returns, so opening a slot into a NESTED frame is sound here — that
         * is the only way `(define (f n) (let loop (...) (set! n ...)) n)` can
         * see the loop's writes.  The one escape route, leaking the loop
         * closure out of the named let, is closed by native 152 below. */
        int opened_frame_slot = 0;
        for (int i = 0; i < n_upvals; i++) {
            if (strcmp(func.upvalues[i].name, loop_name) == 0) continue;
            int direct = func.upvalues[i].is_local;
            if (direct && c->enclosing != NULL) opened_frame_slot = 1;
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(i)));
            chunk_emit(c, OP_CONST,
                       chunk_add_const(c, INT_VAL(func.upvalues[i].enclosing_slot)));
            chunk_emit(c, OP_NATIVE_CALL, direct ? 151 : 252);
            chunk_emit(c, OP_POP, 0);
        }

        /* Store closure in loop_slot */
        chunk_emit(c, OP_SET_LOCAL, loop_slot);

        /* Note: self-reference upvalue is already patched by OP_CLOSE_UPVALUE
         * at line above (after OP_CLOSURE). No additional open_upvalues needed. */

        /* Keep the live callee and preceding arguments in the compiler's
         * slot model while lowering each initializer. A nested let otherwise
         * assigns its first local to the callee's slot and reads a closure
         * instead of its own value (e.g. Taylor-model Horner initialization). */
        int call_locals = c->n_locals;
        chunk_emit(c, OP_GET_LOCAL, loop_slot);
        add_operand_local(c);
        for (int i = 0; i < bindings->n_children; i++) {
            Node* b = bindings->children[i];
            if (b->type == N_LIST && b->n_children >= 2)
                compile_expr(c, b->children[1], 0);
            else
                chunk_emit(c, OP_NIL, 0);
            add_operand_local(c);
        }
        int body_tail = 1 > 0 ? 0 : tail; /* don't tail-call — need POPN cleanup */
        chunk_emit(c, body_tail ? OP_TAIL_CALL : OP_CALL, bindings->n_children);
        c->n_locals = call_locals; /* CALL consumed callee and initial values. */

        /* The loop is finished, so every by-reference slot it opened into THIS
         * frame must be closed (native 152) before the frame can go away.  A
         * loop closure that never escaped is unreachable from here on; one that
         * did escape keeps the values it last saw instead of a dangling alias
         * into a frame that is about to be reused. */
        if (opened_frame_slot) {
            chunk_emit(c, OP_GET_LOCAL, loop_slot);
            chunk_emit(c, OP_NATIVE_CALL, 152);
            chunk_emit(c, OP_POP, 0);
        }

        /* Cleanup */
        free(const_map_nl);
        chunk_free_arrays(&func);
        chunk_emit(c, OP_POPN, 1); /* remove loop function slot */
        c->n_locals = saved_locals;
        c->scope_depth--;
        return;
    }

    /* (let ((var val) ...) body) — compile using stack locals.
     * Variables that are both captured by closures AND mutated via set!
     * are heap-boxed: stored in a 1-element vector so all closures share state. */
    if (is_sym(head, "let") && node->n_children >= 3 && node->children[1]->type == N_LIST) { compile_form_let(c, node, tail); return; }

    /* (let* ((var val) ...) body) — sequential bindings */
    if (is_sym(head, "let*") && node->n_children >= 3 && node->children[1]->type == N_LIST) { compile_form_let_star(c, node, tail); return; }

    /* (letrec ((var val) ...) body) — recursive bindings with open upvalues.
     *
     * Letrec semantics: all bindings are visible to all initializers.
     * Implementation:
     * 1. Push NIL placeholders for all bindings
     * 2. Compile each initializer (lambdas capture open upvalue refs to stack slots)
     * 3. SET_LOCAL each initializer result to its slot
     * 4. Now all closures' open upvalues point to the correct stack slots
     * 5. When a closure reads GET_UPVALUE, it reads the current stack value (open ref)
     *
     * The key: compile_expr for the lambda creates a closure. The closure's upvalues
     * capture VALUES from the stack (which are NIL at creation time). We need them
     * to capture REFERENCES instead.
     *
     * Simplest correct approach: after creating all closures and SET_LOCAL'ing them,
     * use NATIVE_CALL to patch each closure's upvalue to read from the stack slot.
     * Or: use OP_CLOSE_UPVALUE to patch each closure's upvalue after all are defined. */
    if (is_sym(head, "letrec") && node->n_children >= 3 && node->children[1]->type == N_LIST) { compile_form_letrec(c, node, tail); return; }

    /* (letrec* ((var val) ...) body) — sequential recursive (R7RS) */
    if (is_sym(head, "letrec*") && node->n_children >= 3 && node->children[1]->type == N_LIST) { compile_form_letrec_star(c, node, tail); return; }

    /* (define name value) or (define (name params...) body) */
    if (is_sym(head, "define") && node->n_children >= 3) { compile_form_define(c, node, tail); return; }

    /* (set! name value) */
    if (is_sym(head, "set!") && node->n_children == 3 && node->children[1]->type == N_SYMBOL) { compile_form_set_bang(c, node, tail); return; }

    /* (do ((var init step) ...) (test result) body ...) */
    if (is_sym(head, "do") && node->n_children >= 3) { compile_form_do(c, node, tail); return; }

    /* (and e1 e2 ...) — short circuit */
    if (is_sym(head, "and") && node->n_children >= 1) {
        /* (and) is the identity of conjunction: #t (R7RS 4.2.1). */
        if (node->n_children == 1) { chunk_emit(c, OP_TRUE, 0); return; }
        /* With one operand, and is just that operand and therefore preserves
         * the surrounding tail position. With multiple operands the first
         * operand must return normally so the short-circuit branch can test it. */
        compile_expr(c, node->children[1], tail && node->n_children == 2);
        for (int i = 2; i < node->n_children; i++) {
            chunk_emit(c, OP_DUP, 0);
            int jf = placeholder(c);
            chunk_emit(c, OP_POP, 0);
            compile_expr(c, node->children[i],
                         tail && i == node->n_children - 1);
            patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
        }
        return;
    }

    /* (or e1 e2 ...) — short circuit */
    if (is_sym(head, "or") && node->n_children >= 1) {
        /* (or) is the identity of disjunction: #f (R7RS 4.2.1). */
        if (node->n_children == 1) { chunk_emit(c, OP_FALSE, 0); return; }
        compile_expr(c, node->children[1], tail && node->n_children == 2);
        for (int i = 2; i < node->n_children; i++) {
            chunk_emit(c, OP_DUP, 0);
            chunk_emit(c, OP_NOT, 0);
            int jf = placeholder(c);
            chunk_emit(c, OP_POP, 0);
            compile_expr(c, node->children[i],
                         tail && i == node->n_children - 1);
            patch(c, jf, OP_JUMP_IF_FALSE, c->code_len);
        }
        return;
    }

    /* (lambda (params...) body) */
    /* (lambda args body) — all args as a list */
    if (is_sym(head, "lambda") && node->n_children >= 3 && node->children[1]->type == N_SYMBOL) { compile_form_lambda(c, node, tail); return; }

    /* (lambda (x y . rest) body) or (lambda (x y) body) — standard and variadic */
    if (is_sym(head, "lambda") && node->n_children >= 3 && node->children[1]->type == N_LIST) { compile_form_lambda_2(c, node, tail); return; }

    /* (quote datum) — compile arbitrary quoted data to cons cells */
    if (is_sym(head, "quote") && node->n_children == 2) {
        compile_quote(c, node->children[1]);
        return;
    }

    /* (quasiquote datum) — compile with unquote/unquote-splicing support */
    if (is_sym(head, "quasiquote") && node->n_children == 2) {
        compile_quasiquote(c, node->children[1], 1);
        return;
    }

    /* New tensor dtype constructor syntax:
     *   (make-tensor dims fill :dtype 'f32)
     *
     * The generic builtins table is fixed-arity, so the optional dtype spelling
     * needs a VM compiler lowering while the two-argument form remains a normal
     * first-class builtin call. */
    if (is_sym(head, "make-tensor") && node->n_children == 5 &&
        node->children[3]->type == N_SYMBOL &&
        (eshkol_syntax_base_is(node->children[3]->symbol, ":dtype") ||
         eshkol_syntax_base_is(node->children[3]->symbol, "#:dtype") ||
         eshkol_syntax_base_is(node->children[3]->symbol, "dtype"))) {
        int __opnd_s = c->n_locals;  /* SW-189: pushed operands are tracked locals */
        compile_expr(c, node->children[1], 0);
        add_operand_local(c);
        compile_expr(c, node->children[2], 0);
        add_operand_local(c);
        compile_expr(c, node->children[4], 0);
        c->n_locals = __opnd_s;
        chunk_emit(c, OP_NATIVE_CALL, 423);
        return;
    }

    /* =========================================================================
     * All functions from here to the syntax-forms block below are handled
     * via the BUILTINS table (emit_builtin_preamble creates first-class
     * closures for each). The compiler must NOT intercept them — user-defined
     * functions with the same name would otherwise be silently bypassed.
     *
     * Any function in the BUILTINS[] array in eshkol_vm.c is accessible via
     * normal global variable lookup and should NOT appear in this compiler.
     * ========================================================================= */
    /* Section removed: all BUILTINS-table functions go through variable lookup */

    /***************************************************************************
     * Syntax forms: let-syntax, letrec-syntax, define-values, syntax-error,
     * include, include-ci, OALR forms, with-region, define-type
     ***************************************************************************/

    /* Scoped bindings are (name rules), not complete define-syntax forms.
     * Register the shared rule representation and restore the outer registry
     * after compiling the body, including error paths. */
    if (is_sym(head, "let-syntax") || is_sym(head, "letrec-syntax")) {
        if (node->n_children < 3 || node->children[1]->type != N_LIST) {
            vm_compile_error("invalid scoped macro bindings", head->symbol);
            return;
        }
        Node* bindings = node->children[1];
        int saved = g_n_macros;
        ++g_macro_scope_depth;
        for (int i = 0; i < bindings->n_children; ++i) {
            Node* binding = bindings->children[i];
            if (binding->type != N_LIST || binding->n_children != 2 ||
                !vm_macro_define_binding((const MacroNode*)binding->children[0],
                                         (const MacroNode*)binding->children[1])) {
                vm_compile_error("invalid scoped macro binding", head->symbol);
                vm_macro_restore(saved);
                --g_macro_scope_depth;
                return;
            }
            vm_macro_capture_definition(&g_macros[g_n_macros - 1], c);
        }
        const int definition_limit =
            (is_sym(head, "letrec-syntax") ? g_n_macros : saved) + 1;
        for (int i = saved; i < g_n_macros; ++i) {
            g_macros[i].definition_limit = definition_limit;
            vm_macro_seal(&g_macros[i]);
        }
        for (int i = 2; i < node->n_children; ++i) {
            compile_expr(c, node->children[i], tail && i == node->n_children - 1);
            if (i + 1 < node->n_children) chunk_emit(c, OP_POP, 0);
        }
        vm_macro_restore(saved);
        --g_macro_scope_depth;
        return;
    }

    /* -- define-values -- */
    if (is_sym(head, "define-values") && node->n_children >= 3) {
        compile_form_define_values(c, node);
        return;
    }

    /* -- syntax-error -- */
    if (is_sym(head, "syntax-error")) {
        const char* detail = (node->n_children >= 2 && node->children[1]->type == N_STRING)
                             ? node->children[1]->string_data : NULL;
        vm_compile_error("syntax-error", detail);
        return;
    }

    if (is_sym(head, "include") || is_sym(head, "include-ci")) {
        vm_compile_include(c, node, tail);
        return;
    }

    /* -- OALR forms (pass-through: ownership enforced at compile-time, not runtime) -- */
    if (is_sym(head, "owned") && node->n_children == 2) { compile_expr(c, node->children[1], tail); return; }
    if (is_sym(head, "move") && node->n_children == 2) { compile_expr(c, node->children[1], tail); return; }
    if (is_sym(head, "borrow") && node->n_children >= 3) {
        /* The borrowed operand is evaluated for its effects and discarded;
         * the body is a sequence whose last expression is the result, so the
         * stack holds exactly one value afterwards, as for begin. */
        compile_expr(c, node->children[1], 0);
        chunk_emit(c, OP_POP, 0);
        for (int i = 2; i < node->n_children; i++) {
            const int last = i == node->n_children - 1;
            compile_expr(c, node->children[i], tail && last);
            if (!last) chunk_emit(c, OP_POP, 0);
        }
        return;
    }
    if (is_sym(head, "shared") && node->n_children == 2) { compile_expr(c, node->children[1], tail); return; }
    if (is_sym(head, "weak-ref") && node->n_children == 2) { compile_expr(c, node->children[1], tail); return; }

    /* -- with-region -- */
    if (is_sym(head, "with-region") && node->n_children >= 2) {
        compile_form_with_region(c, node, tail);
        return;
    }

    /* -- define-type (type alias: compile-time only, no runtime effect). It
     *    is not a definition of a variable, so like every expression it
     *    leaves one value -- the unspecified value -- for its context to
     *    consume, and the enclosing sequence's pop stays balanced. -- */
    if (is_sym(head, "define-type")) { chunk_emit(c, OP_VOID, 0); return; }

    /* -- Hardware layouts, compile-time layout metrics, static-assert, field access, unsafe-asm -- */
    if (is_sym(head, "define-layout") && !vm_head_user_rebound(c, head)) {
        vm_register_hardware_layout(node, 1);
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if (is_sym(head, "static-assert") && !vm_head_user_rebound(c, head)) {
        if (node->n_children < 2 || node->n_children > 3) {
            vm_compile_error("static-assert requires 1 condition and optional message string", NULL);
            chunk_emit(c, OP_NIL, 0);
            return;
        }
        const char* msg = "assertion condition evaluated to false";
        if (node->n_children == 3 && node->children[2]->type == N_STRING &&
            node->children[2]->string_data) {
            msg = node->children[2]->string_data;
        }
        int64_t val = 0;
        if (vm_eval_const_layout_expr(node->children[1], &val, "static-assert") && val == 0) {
            vm_compile_error("static-assert failed", msg);
        }
        chunk_emit(c, OP_NIL, 0);
        return;
    }
    if ((is_sym(head, "sizeof") || is_sym(head, "alignof")) && !vm_head_user_rebound(c, head)) {
        int is_sizeof = is_sym(head, "sizeof");
        const char* who = is_sizeof ? "sizeof" : "alignof";
        if (node->n_children != 2) {
            vm_compile_error("sizeof/alignof requires 1 type/layout argument", who);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            return;
        }
        uint64_t sz = 0, al = 1;
        if (!vm_resolve_layout_type_metrics(node->children[1], &sz, &al, who)) {
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            return;
        }
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)(is_sizeof ? sz : al))));
        return;
    }
    if ((is_sym(head, "offsetof") || is_sym(head, "bit-offset")) && !vm_head_user_rebound(c, head)) {
        int is_offsetof = is_sym(head, "offsetof");
        const char* who = is_offsetof ? "offsetof" : "bit-offset";
        if (node->n_children != 3 ||
            node->children[1]->type != N_SYMBOL ||
            node->children[2]->type != N_SYMBOL) {
            vm_compile_error("offsetof/bit-offset requires (<layout> <field>)", who);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            return;
        }
        const VmLayoutDef* layout = vm_find_layout(node->children[1]->symbol);
        if (!layout) {
            vm_compile_error("unknown layout", node->children[1]->symbol);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            return;
        }
        const VmLayoutField* field = vm_find_layout_field(layout, node->children[2]->symbol);
        if (!field) {
            vm_compile_error("unknown layout field", node->children[2]->symbol);
            chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(0)));
            return;
        }
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL((int64_t)(is_offsetof ? field->byte_offset : field->bit_offset))));
        return;
    }
    if (is_sym(head, "field-addr") && !vm_head_user_rebound(c, head)) {
        vm_compile_layout_field_access(c, node, 0, 0, 1, "field-addr");
        return;
    }
    if (is_sym(head, "field-ref") && !vm_head_user_rebound(c, head)) {
        vm_compile_layout_field_access(c, node, 0, 0, 0, "field-ref");
        return;
    }
    if (is_sym(head, "field-set!") && !vm_head_user_rebound(c, head)) {
        vm_compile_layout_field_access(c, node, 1, 0, 0, "field-set!");
        return;
    }
    if (is_sym(head, "volatile-field-ref") && !vm_head_user_rebound(c, head)) {
        vm_compile_layout_field_access(c, node, 0, 1, 0, "volatile-field-ref");
        return;
    }
    if (is_sym(head, "volatile-field-set!") && !vm_head_user_rebound(c, head)) {
        vm_compile_layout_field_access(c, node, 1, 1, 0, "volatile-field-set!");
        return;
    }
    if (is_sym(head, "unsafe-asm") && !vm_head_user_rebound(c, head)) {
        vm_compile_unsafe_asm(c, node);
        return;
    }

    /* -- forall (polymorphic type annotation form: compile-time only, evaluates body if 3+ children) -- */
    if (is_sym(head, "forall") && !vm_head_user_rebound(c, head)) {
        if (node->n_children >= 3) {
            compile_expr(c, node->children[node->n_children - 1], tail);
        } else {
            chunk_emit(c, OP_VOID, 0);
        }
        return;
    }

    /* -- extern-var (typed foreign variable declaration: compile-time checked) -- */
    if (is_sym(head, "extern-var") && !vm_head_user_rebound(c, head)) {
        if (node->n_children < 3 || node->children[1]->type != N_SYMBOL ||
            node->children[2]->type != N_SYMBOL) {
            vm_compile_error("extern-var: expected (extern-var type name)", NULL);
            return;
        }
        vm_compile_error("extern-var: foreign variable symbol is not permitted in this VM capability policy",
                         node->children[2]->symbol);
        return;
    }

    /* A declaration yields the unspecified value. An ascription checks its
     * evaluated operand before yielding that same value. */
    if (is_sym(head, ":") && node->n_children == 3 && !vm_head_user_rebound(c, head)) {
        chunk_emit(c, OP_VOID, 0);
        return;
    }
    if (is_sym(head, "the") && node->n_children == 3 && !vm_head_user_rebound(c, head)) {
        compile_expr(c, node->children[2], 0);
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(vm_ascription_tags(node->children[1]))));
        chunk_emit(c, OP_NATIVE_CALL, VM_NATIVE_CHECK_ASCRIPTION);
        return;
    }

    /* -- HoTT forms (ADR-0043): the cubical kernel, through the driver's hook -- */
    if (is_sym(head, "hott") || is_sym(head, "hott-eval")) { compile_hott_form(c, node); return; }


    if (is_sym(head, "vref") && node->n_children == 3) {
        int s = c->n_locals;
        compile_operands_tracked(c, node, 1, 2);
        c->n_locals = s;
        chunk_emit(c, OP_VEC_REF, 0); return;
    }

    /* SW-31: real? lowers to native 1697 (the whole tower minus COMPLEX)
     * instead of aliasing the number? opcode, which omitted RATIONAL/BIGNUM. */
    if (is_sym(head, "real?") && node->n_children == 2) {
        compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NATIVE_CALL, 1697); return;
    }

    if (is_sym(head, "ptr->string") && node->n_children == 2 && !vm_head_user_rebound(c, head)) {
        compile_expr(c, node->children[1], 0); chunk_emit(c, OP_NATIVE_CALL, 2373); return;
    }

    /* `derivative` curried form (ESH-0369): `(derivative f)` with no point is
     * the documented spelling that returns f' as a first-class procedure. The
     * VM reaches `derivative` as native call id 393, which pops exactly
     * (f, x) — so the curried form used to pop garbage off the operand stack
     * and bind a non-callable, and applying it failed with "calling
     * non-function". Lower it the same way `gradient` lowers its curry (see
     * below): synthesize
     *     (lambda (__dx__) (derivative <f> __dx__))
     * from existing forms, so no builtin is added (the builtin count, and
     * therefore the top-level slot layout, is unchanged) and the curried form
     * reaches native 393 with exactly the same (f, x) as the direct form —
     * hence identical values.
     *
     * FIRST order only. Differentiating the resulting closure again is nested
     * differentiation, which the VM's flat single-perturbation dual cannot
     * represent; native call 393 now RAISES for a dual-valued point rather
     * than fabricating 0 (see vm_native.c case 393), so the unsupported case
     * is loud. Tracked as a native-only row in tests/vm_parity/PARITY.tsv. */
    if (is_sym(head, "derivative") && node->n_children == 2) {
        Node* inner = make_call_node("derivative");
        add_child(inner, node->children[1]);
        add_child(inner, make_symbol_node("__dx__"));
        Node* params = make_node(N_LIST);          /* (__dx__) — one FIXED param */
        add_child(params, make_symbol_node("__dx__"));
        Node* lam = make_call_node("lambda");
        add_child(lam, params);
        add_child(lam, inner);
        compile_expr(c, lam, tail);
        /* Synthetic wrapper nodes intentionally leak (bounded, one per curried
         * occurrence); children[1] is shared with `node` and is freed with the
         * top-level AST, so it must NOT be freed here — same ownership rule as
         * the `gradient` curry below. */
        return;
    }

    /* `gradient` special form: currying + point-spreading, lowered so the
     * callable stays on the operand stack of the native gradient primitive
     * (call id 750) rather than being routed through an intermediate Scheme
     * wrapper frame — a first-class/named loss reached through `f` is then
     * differentiated by the closure bridge exactly as the native path does.
     * Forms:
     *   (gradient f point)  -> native 750 directly (f, point on the stack)
     *   (gradient f)        -> a curry closure that, applied to a single
     *                          collection passes it whole, to a single scalar
     *                          stays scalar, and to N scalars gathers a vector
     *   (gradient f x y …)  -> (gradient f (vector x y …))
     * The curry closure is synthesized from existing forms (no dedicated
     * builtin, so the builtin count — and thus top-level slot layout — is
     * unchanged), and the curried ((gradient f) …) form is that closure
     * applied to its arguments; every surface form reaches native 750 with the
     * same (f, point), so direct/wrapped/curried agree bit-for-bit. */
    if (is_sym(head, "gradient") && node->n_children >= 2) {
        if (node->n_children == 3) {
            int s = c->n_locals;
            compile_operands_tracked(c, node, 1, 2); /* push f, then point */
            c->n_locals = s;
            chunk_emit(c, OP_NATIVE_CALL, 750);
            return;
        }
        Node* fexpr = node->children[1];
        if (node->n_children == 2) {
            /* (lambda __ga__
             *   (if (if (pair? __ga__) (null? (cdr __ga__)) #f)
             *       (gradient <f> (car __ga__))
             *       (gradient <f> (list->vector __ga__)))) */
            Node* single = make_call_node("if");
            {   Node* isp = make_call_node("pair?");
                add_child(isp, make_symbol_node("__ga__"));
                Node* isn = make_call_node("null?");
                Node* cdrn = make_call_node("cdr");
                add_child(cdrn, make_symbol_node("__ga__"));
                add_child(isn, cdrn);
                add_child(single, isp);
                add_child(single, isn);
                Node* f_false = make_node(N_BOOL); f_false->numval = 0;
                add_child(single, f_false);
            }
            Node* whole = make_call_node("gradient");
            add_child(whole, fexpr);
            {   Node* carn = make_call_node("car");
                add_child(carn, make_symbol_node("__ga__"));
                add_child(whole, carn); }
            Node* spread = make_call_node("gradient");
            add_child(spread, fexpr);
            {   Node* l2v = make_call_node("list->vector");
                add_child(l2v, make_symbol_node("__ga__"));
                add_child(spread, l2v); }
            Node* dispatch = make_call_node("if");
            add_child(dispatch, single);
            add_child(dispatch, whole);
            add_child(dispatch, spread);
            Node* lam = make_call_node("lambda");
            add_child(lam, make_symbol_node("__ga__"));
            add_child(lam, dispatch);
            compile_expr(c, lam, tail);
            /* Synthetic wrapper nodes intentionally leak (bounded, one per
             * curried occurrence); `fexpr` is shared with `node` and freed with
             * the top-level AST, so it must NOT be freed here. */
            return;
        }
        /* n_children >= 4: (gradient f a b …) -> (gradient f (vector a b …)). */
        Node* vec = make_call_node("vector");
        for (int i = 2; i < node->n_children; i++) add_child(vec, node->children[i]);
        Node* grad = make_call_node("gradient");
        add_child(grad, fexpr);
        add_child(grad, vec);
        compile_expr(c, grad, tail);
        return;
    }

    /* Function call: (f arg1 arg2 ...)
     * Register each pushed value as an anonymous local so n_locals tracks
     * the actual stack depth. This prevents let/letrec inside arguments
     * from allocating slots that conflict with operand stack values. */
    if (head->type == N_SYMBOL || head->type == N_LIST) {
        int argc = node->n_children - 1;
        int pad_absent_args = 0;
        /* P8 axis-3 parity (see vm_builtin_arity_at_index): a call to a raw
         * BUILTINS[] op with the wrong argument count used to compile clean
         * and read an uninitialised local at runtime — native has refused it
         * at compile time since ESH-0362. Resolve the head the way the call
         * itself will (innermost chunk first, latest binding within a chunk)
         * and apply the raw op's arity only when the resolved binding IS the
         * preamble's own: a prelude wrapper, a user redefinition or a lambda
         * parameter all resolve elsewhere and carry their own arity. Gated on
         * g_vm_user_locals_base > 0 so the prelude, which calls these names
         * through its own wrappers while it is still being compiled, is not
         * under test here; the P8 divergence lives in user source. */
        int builtin_operands = -1;   /* the opcode's operand count, when the head
                                      * resolves to a raw BUILTINS[] binding */
        if (head->type == N_SYMBOL && g_vm_user_locals_base > 0) {
            int decl_arity = -1;
            for (FuncChunk* p = c; p; p = p->enclosing) {
                int li = -1;
                for (int i = p->n_locals - 1; i >= 0; i--) {
                    if (!p->locals[i].compiler_temporary && strcmp(p->locals[i].name, head->symbol) == 0) { li = i; break; }
                }
                if (li < 0) continue;
                if (p->enclosing == NULL) {
                    decl_arity = vm_builtin_arity_at_index(li, head->symbol);
                    builtin_operands = vm_builtin_operands_at_index(li, head->symbol);
                }
                break;  /* nearest binding wins; anything else shadows the raw op */
            }
            /* Only TOO FEW arguments are refused. The preamble body loads
             * exactly `arity` locals, so a short call reads a slot no caller
             * wrote — the memory-unsafe direction, and the one the axis-3
             * sweep probes (it builds its wrong-arity program with arity-1).
             * Surplus arguments are simply never loaded, and several public
             * procedures reach their raw op that way today. The raw `error`
             * entry is explicitly variadic and packs its tail before native
             * dispatch, so `(error msg a b)` preserves both irritants. */
            if (decl_arity >= 0 && argc < decl_arity) {
                /* The wording is the SHARED one (arity_contract.h), not a
                 * private snprintf: native lowering renders the same sentence
                 * for the same refusal, which is what lets the P8 axis-3
                 * ratchet see the two engines agree instead of reading two
                 * unrelated fatals. */
                char arity_msg[192];
                eshkol_format_arity_mismatch(arity_msg, sizeof(arity_msg),
                                             head->symbol, decl_arity, argc);
                vm_compile_error(arity_msg, NULL);
            }
            /* At or above the minimum but below the opcode's operand count —
             * or ANY count below it, for a row that declares itself variadic
             * and so states no minimum at all (`gcd`, `lcm`, whose native
             * lowering answers a zero-argument call with the R7RS identity).
             * A variadic row is the WORSE case, not an exempt one: the refusal
             * above never fires for it, so `(gcd)` used to compile clean and
             * die at the closure call wanting both operands.
             * Either way the caller has legally OMITTED an argument,
             * and the missing operands are this call site's to supply. Nothing
             * else can: emit_builtin_preamble() compiles the body as `arity`
             * unconditional OP_GET_LOCAL loads and the closure's runtime arity
             * check (vm_check_closure_arity) wants exactly that many, so a
             * short call either arrives complete or reads a slot no caller
             * wrote. Padding here keeps BOTH checks exact and leaves the
             * DEFAULT to the one place that knows it — the native op, which
             * recognises ESHKOL_ABSENT_ARG (vm_native_absent()). */
            if (builtin_operands > argc && (decl_arity < 0 || argc >= decl_arity))
                pad_absent_args = builtin_operands - argc;
        }
        int saved_locals = c->n_locals;
        compile_expr(c, head, 0);  /* push function */
        add_temporary_local(c, "__call_func__");
        for (int i = 1; i < node->n_children; i++) {
            if (i == 2 && builtin_operands == 0 &&
                (is_sym(head, "tensor-reduce") || is_sym(head, "tensor-reduce-all")) &&
                node->children[i]->type == N_SYMBOL)
                compile_quote(c, node->children[i]);
            else compile_expr(c, node->children[i], 0);
            add_temporary_local(c, "__call_arg__");
        }
        for (int i = 0; i < pad_absent_args; i++) {
            /* ESHKOL_ABSENT_ARG — the marker the native op reads as "this
             * documented-optional argument was not supplied". OP_VOID is the
             * VM's unspecified value and is not a value any expression in a
             * source program evaluates to, so an op cannot mistake a real
             * argument for an absent one. */
            chunk_emit(c, OP_VOID, 0);
            add_temporary_local(c, "__call_arg__");
            argc++;
        }
        const int emit_tail_call = vm_tail_call_allowed(c, head, tail);
        if (emit_tail_call) {
            for (int i = 0; i < c->guard_pop_on_self_tail; i++)
                chunk_emit(c, OP_POP_HANDLER, 0);
        }
        /* Keep the coverage marker adjacent to its actual call opcode. */
        if (head->type == N_SYMBOL && vm_language_coverage_compilation_enabled()) {
            chunk_emit(c, OP_LANGUAGE_COVERAGE_CALL,
                       (int)vm_language_coverage_name_hash(head->symbol));
        }
        vm_emit_call(c, argc, emit_tail_call);
        c->n_locals = saved_locals; /* CALL consumed func+args, restore n_locals */
        return;
    }

    fprintf(stderr, "WARNING: unhandled: %s\n", head->type == N_SYMBOL ? head->symbol : "(?)");
    chunk_emit(c, OP_NIL, 0);
}


/* ── Peephole Optimization (from compiler) ── */

/* ── Identifier reclamation ──────────────────────────────────────────────
 * Run when the outermost compiler section ends (see "Identifier storage").
 * Marks every pool name a registry entry refers to, frees the rest, and
 * rebuilds the table at a size proportional to what is kept. A sweep runs
 * once the pool holds twice what the last one kept (and at least 1024
 * names), so its cost is amortized over the names interned since. */
static void vm_names_mark(unsigned char* marks, const char* name) {
    long slot = vm_names_slot_of(name);
    if (slot >= 0) marks[slot] = 1;
}

static void vm_names_reclaim(void) {
    if (!g_vm_names_cap) return;
    if (!vm_names_sweep_always() &&
        (g_vm_names_count < 1024 ||
         g_vm_names_count < 2 * g_vm_names_kept_at_last_sweep))
        return;
    unsigned char* marks = (unsigned char*)vm_process_realloc(NULL, g_vm_names_cap);
    if (!marks) return;
    memset(marks, 0, g_vm_names_cap);
    for (int i = 0; i < g_vm_n_redefined; ++i)
        vm_names_mark(marks, g_vm_redefined_names[i]);
    for (int i = 0; i < g_vm_n_boxed_names; ++i)
        vm_names_mark(marks, g_vm_boxed_names[i]);
    for (int i = 0; i < g_vm_n_forward_functions; ++i)
        vm_names_mark(marks, g_vm_forward_function_names[i]);
    for (int i = 0; i < g_vm_n_planned_libraries; ++i)
        vm_names_mark(marks, g_vm_planned_libraries[i]);
    for (int i = 0; i < g_vm_n_import_bindings; ++i) {
        vm_names_mark(marks, g_vm_import_bindings[i].alias);
        vm_names_mark(marks, g_vm_import_bindings[i].target);
    }
    for (int i = 0; i < g_vm_n_private_imports; ++i)
        vm_names_mark(marks, g_vm_private_imports[i]);
    for (int i = 0; i < g_vm_n_public_imports; ++i)
        vm_names_mark(marks, g_vm_public_imports[i]);
    for (int i = 0; i < g_vm_n_layouts; ++i) {
        vm_names_mark(marks, g_vm_layouts[i].name);
        for (int f = 0; f < g_vm_layouts[i].n_fields; ++f) {
            vm_names_mark(marks, g_vm_layouts[i].fields[f].name);
            vm_names_mark(marks, g_vm_layouts[i].fields[f].type_name);
        }
    }
    for (int i = 0; i < g_compiler_ctx.n_unit_libraries; ++i) {
        vm_names_mark(marks, g_compiler_ctx.unit_libraries[i].name);
        for (int e = 0; e < g_compiler_ctx.unit_libraries[i].n_exports; ++e)
            vm_names_mark(marks, g_compiler_ctx.unit_libraries[i].exports[e]);
    }
    size_t kept = 0;
    for (size_t i = 0; i < g_vm_names_cap; ++i) kept += g_vm_names[i] && marks[i];
    /* The kept names move to a table sized for them (load at most one half);
     * when that table cannot be had, nothing is freed this time. */
    size_t cap = 1024;
    while (cap < 2 * kept + 2) cap *= 2;
    char** table = (char**)vm_process_realloc(NULL, cap * sizeof(char*));
    if (!table) {
        vm_process_free(marks);
        return;
    }
    memset(table, 0, cap * sizeof(char*));
    for (size_t i = 0; i < g_vm_names_cap; ++i) {
        char* name = g_vm_names[i];
        if (!name) continue;
        if (!marks[i]) {
            vm_process_free(name);
            continue;
        }
        size_t at = vm_name_hash(name) & (cap - 1);
        while (table[at]) at = (at + 1) & (cap - 1);
        table[at] = name;
    }
    vm_process_free(marks);
    vm_process_free(g_vm_names);
    g_vm_names = table;
    g_vm_names_cap = cap;
    g_vm_names_count = kept;
    g_vm_names_kept_at_last_sweep = kept;
}

/* The number of names the pool holds (the VM self-test checks it stays
 * bounded under repeated evaluation). */
static size_t vm_names_pool_count(void) { return g_vm_names_count; }
