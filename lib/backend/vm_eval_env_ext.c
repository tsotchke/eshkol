/* ADR-0064 eval, reflection, and AD lowering. Included after vm_compiler.c. */

#ifndef HEAP_ENV
#define HEAP_ENV 36
#endif
#ifndef VAL_ENV
#define VAL_ENV 38
#endif

enum {
    VM_EVAL = 2820, VM_INTERACTION_ENV, VM_CURRENT_ENV, VM_NULL_ENV,
    VM_EVAL_PACKED, VM_INTERACTION_ENV_PACKED, VM_CURRENT_ENV_PACKED,
    VM_NULL_ENV_PACKED, VM_DIRECTIONAL_EVAL, VM_LAPLACIAN_EVAL,
    VM_DIFF_QUOTED, VM_MAKE_DUAL_NUMBER, VM_DUAL_NUMBER_P,
    VM_AUTODIFF_FORWARD, VM_AUTODIFF_REVERSE,
    VM_RESERVED_2835, VM_RESERVED_2836, VM_RESERVED_2837,
    VM_RESERVED_2838, VM_RESERVED_2839
};

static const char* const vm_env_names[] = {
    "eval", "interaction-environment", "environment", "null-environment"
};
static const int vm_env_min[] = {1, 0, 0, 0};
static const int vm_env_max[] = {2, 0, 0, 1};

static int vm_eval_compile_mode; /* 0 normal, 1 interaction, 2 syntax only */

static int vm_eval_unbound(const char* name) {
    if (!vm_eval_compile_mode) return 0;
    vm_compile_error("eval: unbound identifier", name);
    return 1;
}

static int vm_eval_allow_head(FuncChunk* c, Node* head) {
    if (head->type != N_SYMBOL || !vm_eval_compile_mode) return 1;
    /* Runtime source must not invoke the compile-time file loader. */
    const char* name = head->symbol;
    if (!strcmp(name, "load") || !strcmp(name, "require") ||
        !strcmp(name, "include") || !strcmp(name, "include-ci") ||
        !strcmp(name, "import") || !strcmp(name, "define-library")) {
        vm_compile_error("eval: file and module forms are unavailable", name);
        return 0;
    }
    if (vm_eval_compile_mode != 2) return 1;
    static const char* const syntax[] = {
        "quote", "quasiquote", "unquote", "unquote-splicing",
        "if", "lambda", "let", "let*", "letrec", "letrec*", "begin",
        "cond", "case", "and", "or", "define", "set!", "do"
    };
    for (size_t i = 0; i < sizeof(syntax) / sizeof(*syntax); ++i)
        if (!strcmp(name, syntax[i])) return 1;
    for (; c; c = c->enclosing)
        if (resolve_macro_local(c, head) >= 0) return 1;
    return !vm_eval_unbound(name);
}

static Node* vm_eval_int(int64_t value) {
    Node* n = make_node(N_NUMBER);
    if (n) { n->is_int = 1; n->ival = value; n->numval = (double)value; }
    return n;
}

/* Transfer ownership only when add_child succeeds. */
static int vm_eval_add(Node* parent, Node* child) {
    if (!child) return 0;
    int before = parent->n_children;
    add_child(parent, child);
    if (parent->n_children != before) return 1;
    free_node(child);
    return 0;
}

static int vm_eval_object(VM* vm, Value v, int type) {
    return v.as.ptr >= 0 && v.as.ptr < vm->heap.next_free &&
        vm->heap.objects[v.as.ptr] && (int)vm->heap.objects[v.as.ptr]->type == type;
}

enum { VM_EVAL_DATUM_LIMIT = 131072, VM_EVAL_DEPTH_LIMIT = 256 };

/* Build reader nodes directly. A symbol or string never becomes source text. */
static Node* vm_eval_datum(VM* vm, Value v, unsigned depth, unsigned* remaining) {
    if (!*remaining || depth == VM_EVAL_DEPTH_LIMIT) return NULL;
    --*remaining;
    switch ((int)v.type) {
    case VAL_INT: return vm_eval_int(v.as.i);
    case VAL_FLOAT: return make_inexact_number_node(v.as.f);
    case VAL_CHAR: {
        Node* n = vm_eval_int(v.as.i);
        if (n) n->is_char = 1;
        return n;
    }
    case VAL_BOOL: {
        Node* n = make_node(N_BOOL);
        if (n) n->numval = v.as.b;
        return n;
    }
    case VAL_STRING:
    case VAL_SYMBOL: {
        VmString* s = vm_value_as_string(vm, v);
        if (!s) return NULL;
        if (v.type == VAL_STRING)
            return make_string_node_n(s->data, (size_t)s->byte_len);
        if (memchr(s->data, 0, (size_t)s->byte_len)) return NULL;
        Node* n = make_node(N_SYMBOL);
        if (n && macro_node_set_symbol_n(n, s->data, (size_t)s->byte_len) != 0) {
            free_node(n);
            return NULL;
        }
        if (n) n->is_verbatim = 1;
        return n;
    }
    case VAL_NIL: return make_node(N_LIST);
    case VAL_PAIR: {
        Node* n = make_node(N_LIST);
        if (!n) return NULL;
        while (v.type == VAL_PAIR) {
            if (!*remaining || !vm_eval_object(vm, v, HEAP_CONS)) goto pair_error;
            --*remaining;
            const HeapObject* cell = vm->heap.objects[v.as.ptr];
            if (!vm_eval_add(n, vm_eval_datum(vm, cell->cons.car, depth + 1, remaining)))
                goto pair_error;
            v = cell->cons.cdr;
        }
        if (v.type == VAL_NIL) return n;
        if (vm_eval_add(n, make_symbol_node(".")) &&
            vm_eval_add(n, vm_eval_datum(vm, v, depth + 1, remaining))) return n;
    pair_error:
        free_node(n);
        return NULL;
    }
    case VAL_VECTOR: {
        if (!vm_eval_object(vm, v, HEAP_VECTOR)) return NULL;
        const HeapObject* object = vm->heap.objects[v.as.ptr];
        const VmVector* vec = (const VmVector*)object->opaque.ptr;
        if (!vec) return NULL;
        Node* n = make_call_node("vector");
        if (!n) return NULL;
        n->is_vector = 1;
        for (int i = 0; i < vec->len; ++i) {
            if (!vm_eval_add(n, vm_eval_datum(vm, vec->items[i], depth + 1, remaining))) {
                free_node(n);
                return NULL;
            }
        }
        return n;
    }
    default: return NULL;
    }
}

static void vm_eval_trim(FuncChunk* c, int code, int constants, int entries) {
    while (c->n_entries > entries) free(c->entries[--c->n_entries].name);
    c->code_len = code;
    c->n_constants = constants;
}

/* A caught condition installs the handler's stack and clears vm->error.
 * Push a value only on normal completion. Pushing a placeholder after the
 * transfer would shift every later top-level binding by one slot. */
static void vm_eval_in_environment(VM* vm, Value datum, int syntax_only) {
    if (datum.type == VAL_INT || datum.type == VAL_FLOAT || datum.type == VAL_CHAR ||
        datum.type == VAL_STRING || datum.type == VAL_BOOL || datum.type == VAL_NIL ||
        datum.type == VAL_VECTOR || datum.type == VAL_RATIONAL ||
        datum.type == VAL_BIGNUM || datum.type == VAL_I128 || datum.type == VAL_COMPLEX) {
        vm_push(vm, datum);
        return;
    }

    FuncChunk* c = vm->eval_chunk;
    if (!c) {
        vm_raise_error_msg(vm, "eval: source environment is unavailable");
        return;
    }
    unsigned remaining = VM_EVAL_DATUM_LIMIT;
    Node* lambda = make_call_node("lambda");
    if (!lambda || !vm_eval_add(lambda, make_node(N_LIST)) ||
        !vm_eval_add(lambda, vm_eval_datum(vm, datum, 0, &remaining))) {
        free_node(lambda);
        vm_raise_error_msg(vm, "eval: unsupported, cyclic, or oversized expression datum");
        return;
    }

    /* Compiling the datum is a compiler section of its own: an eval the
     * program performs while it runs gives back the names it interned. */
    vm_compile_section_enter();
    int old_code = c->code_len, old_constants = c->n_constants, old_entries = c->n_entries;
    int old_depth = c->stack_depth, old_locals = c->n_locals;
    int old_compile_failed = vm_compile_failed(), old_mode = vm_eval_compile_mode;
    VmModuleStateSnapshot before;
    vm_module_state_snapshot(&before);
    while (c->n_locals > 0 && c->locals[c->n_locals - 1].slot >= vm->global_top)
        --c->n_locals;
    if (syntax_only) c->n_locals = 0;
    c->stack_depth = c->n_locals;
    vm_clear_compile_failure();
    vm_eval_compile_mode = syntax_only ? 2 : 1;
    compile_expr(c, lambda, 0);
    chunk_emit(c, OP_HALT, 0);
    int failed = vm_compile_failed() || c->code_len <= old_code ||
        c->code[c->code_len - 1].op != OP_HALT;
    vm_eval_compile_mode = old_mode;
    g_vm_compile_failed = old_compile_failed;
    vm_module_state_restore(&before);
    c->n_locals = old_locals;
    c->stack_depth = old_depth;
    free_node(lambda);
    /* Sweeps here too: an embedded session may never reach another top-level
     * compilation boundary, so an eval loop is exactly the case the pool has
     * to stay bounded through. */
    vm_compile_section_leave(1);

    if (!failed && vm_ensure_const_cap(vm, c->n_constants)) {
        Instr* code = realloc(vm->code, (size_t)c->code_len * sizeof(*code));
        if (code) {
            vm->code = code;
            memcpy(code + old_code, c->code + old_code,
                   (size_t)(c->code_len - old_code) * sizeof(*code));
            memcpy(vm->constants + old_constants, c->constants + old_constants,
                   (size_t)(c->n_constants - old_constants) * sizeof(Value));
            vm->code_len = c->code_len;
            vm->n_constants = c->n_constants;

            /* Run the compiler's closure constructor in the root frame.
             * It captures live global slots using the ordinary closure ABI. */
            /* The constructor names binding slots only, all of them below
             * the current boundary, so it runs unshifted even when the
             * calling top-level form was re-entered. */
            int pc = vm->pc, fp = vm->fp, sp = vm->sp;
            int control_shift = vm->control_shift;
            vm->pc = old_code;
            vm->fp = 0;
            vm->control_shift = 0;
            ++vm->native_call_depth;
            vm_run(vm);
            --vm->native_call_depth;
            Value closure = vm->sp == sp + 1 ? vm->stack[sp] : NIL_VAL;
            vm->sp = sp;
            vm->fp = fp;
            vm->pc = pc;
            vm->control_shift = control_shift;
            vm->halted = 0;
            if (!vm->error && closure.type == VAL_CLOSURE) {
                Value result = vm_call_closure_from_native(vm, closure, NULL, 0);
                if (!vm->error && vm->pc == pc) vm_push(vm, result);
                return;
            }
            if (!vm->error) vm_raise_error_msg(vm, "eval: closure construction failed");
            return;
        }
    }
    vm_eval_trim(c, old_code, old_constants, old_entries);
    vm_raise_error_msg(vm, "eval: expression could not be compiled");
    return;
}

static Value vm_env_descriptor(VM* vm, int syntax_only) {
    int32_t handle = heap_alloc(&vm->heap);
    if (handle < 0) {
        vm->error = 1;
        return NIL_VAL;
    }
    HeapObject* obj = vm->heap.objects[handle];
    obj->type = HEAP_ENV;
    obj->cons.car = BOOL_VAL(syntax_only);
    return (Value){.type = VAL_ENV, .as.ptr = handle};
}

static void vm_read_late_global(VM* vm) {
    if (vm->sp <= 0) {
        vm_raise_error_msg(vm, "invalid late global reference");
        return;
    }
    Value key = vm_pop(vm);
    VmString* name = key.type == VAL_STRING ? vm_value_as_string(vm, key) : NULL;
    if (!name || !name->data || memchr(name->data, 0, (size_t)name->byte_len)) {
        vm_raise_error_msg(vm, "invalid late global name");
        return;
    }
    /* eval_chunk owns the public root-local metadata for this instance; the
     * ESKB environment section reconstructs the same table after a load. */
    FuncChunk* root = (FuncChunk*)vm->eval_chunk;
    for (int i = root ? root->n_locals - 1 : -1; i >= 0; --i) {
        const Local* local = &root->locals[i];
        int slot = local->slot;
        if (local->compiler_temporary || local->depth != 0 || !local->name ||
            slot < 0 || slot >= vm->global_top || slot >= vm->sp ||
            strcmp(local->name, name->data) != 0) continue;
        if (vm->active_tape && vm->sp < STACK_SIZE)
            vm->ad_node_map[vm->sp] = vm->ad_node_map[slot];
        vm_push(vm, vm->stack[slot]);
        if (local->boxed && !vm->error) {
            vm_push(vm, INT_VAL(0));
            if (!vm->error) vm_exec_vec_ref(vm);
        }
        return;
    }
    char message[512];
    snprintf(message, sizeof(message), "undefined variable '%s'", name->data);
    vm_raise_error_msg(vm, message);
}

static int vm_eval_env_ext_dispatch(VM* vm, int fid) {
    if (fid == VM_NATIVE_LATE_GLOBAL_READ) {
        vm_read_late_global(vm);
        return 1;
    }
    if (fid >= VM_RESERVED_2835 && fid <= VM_RESERVED_2839) {
        vm_raise_error_msg(vm, "Wave 4B reserved native ID");
        return 1;
    }
    if (fid == VM_MAKE_DUAL_NUMBER) { vm_dispatch_native(vm, 370); return 1; }
    if (fid == VM_DUAL_NUMBER_P) { vm_dispatch_native(vm, 1849); return 1; }
    if (fid == VM_AUTODIFF_FORWARD) { vm_dispatch_native(vm, 393); return 1; }
    if (fid == VM_AUTODIFF_REVERSE) { vm_dispatch_native(vm, 1840); return 1; }
    if (fid == VM_DIFF_QUOTED) {
        vm_raise_error_msg(vm, "diff: symbolic differentiation of a quoted expression is not yet implemented");
        return 1;
    }
    if (fid == VM_DIRECTIONAL_EVAL || fid == VM_LAPLACIAN_EVAL) {
        int directional = fid == VM_DIRECTIONAL_EVAL;
        if (vm->sp - vm->fp < 2 + directional) {
            vm->error = 1;
            return 1;
        }
        Value direction = directional ? vm_peek(vm, 0) : NIL_VAL;
        Value point = vm_peek(vm, directional);
        Value f = vm_peek(vm, directional + 1);
        /* The existing level implementation handles both nested carriers and
         * a single formal parameter receiving a collection. */
        int collection = point.type == VAL_VECTOR || point.type == VAL_PAIR ||
                         point.type == VAL_TENSOR;
        if (directional && collection && vm_closure_arity(vm, f) == 1) {
            int64_t length = 0, dir_length = 0;
            (void)vm_ad_extract_point(vm, point, &length, NULL);
            (void)vm_ad_extract_point(vm, direction, &dir_length, NULL);
            if (length > 0 && length == dir_length) {
                Value* p = vm_ad_point_values(vm, point, length);
                Value* d = vm_ad_point_values(vm, direction, length);
                vm->sp -= 3;
                if (!p || !d) vm_raise_error_msg(vm, "directional-derivative: allocation failed");
                else {
                    Value result = vm_ad_level_directional(vm, f, p, d, (int)length, 1);
                    if (!vm->error) vm_push(vm, result);
                }
                return 1;
            }
        }
        vm_dispatch_native(vm, directional ? 756 : 755);
        return 1;
    }
    if (fid < VM_EVAL || fid > VM_NULL_ENV_PACKED) return 0;

    const int packed = fid >= VM_EVAL_PACKED;
    const int op = fid - (packed ? VM_EVAL_PACKED : VM_EVAL);
    Value argc = vm_pop(vm), args[2] = {NIL_VAL, NIL_VAL};
    int64_t count = 0;
    if (packed) {
        Value rest = argc;
        while (rest.type == VAL_PAIR && count <= vm_env_max[op]) {
            if (!vm_eval_object(vm, rest, HEAP_CONS)) break;
            HeapObject* cell = vm->heap.objects[rest.as.ptr];
            if (count < 2) args[count] = cell->cons.car;
            ++count;
            rest = cell->cons.cdr;
        }
        if (rest.type != VAL_NIL) count = vm_env_max[op] + 1;
    } else {
        if (argc.type != VAL_INT || argc.as.i < 0 || argc.as.i > vm->sp - vm->fp) {
            vm->error = 1;
            return 1;
        }
        count = argc.as.i;
        if (count <= 2)
            for (int i = 0; i < count; ++i) args[i] = vm->stack[vm->sp - count + i];
        vm->sp -= (int)count;
    }
    if (count < vm_env_min[op] || count > vm_env_max[op]) {
        char message[112];
        snprintf(message, sizeof(message), "%s requires %d to %d arguments",
                 vm_env_names[op], vm_env_min[op], vm_env_max[op]);
        fprintf(stderr, "%s\n", message);
        vm->error = 1;
        return 1;
    }
    if (op) {
        vm_push(vm, vm_env_descriptor(vm, op == VM_NULL_ENV - VM_EVAL));
        return 1;
    }
    int syntax_only = 0;
    if (count == 2) {
        Value env = args[1];
        if (env.type != VAL_ENV || !vm_eval_object(vm, env, HEAP_ENV)) {
            vm_raise_error_msg(vm, "eval: expected an environment");
            return 1;
        }
        syntax_only = vm->heap.objects[env.as.ptr]->cons.car.as.b;
    }
    vm_eval_in_environment(vm, args[0], syntax_only);
    return 1;
}

static int vm_diff_number(const Node* node, double value) {
    return node && node->type == N_NUMBER && !node->is_char &&
        !node->is_bignum && node->numval == value;
}

static Node* vm_diff_unary(const char* name, Node* a) {
    if (a && !strcmp(name, "-") && a->type == N_NUMBER && !a->is_char &&
        !a->is_bignum) {
        double value = a->numval;
        free_node(a);
        return value == 0 ? vm_eval_int(0) : make_inexact_number_node(-value);
    }
    Node* n = make_call_node(name);
    if (!n) { free_node(a); return NULL; }
    if (vm_eval_add(n, a)) return n;
    free_node(n);
    return NULL;
}

static Node* vm_diff_binary(const char* name, Node* a, Node* b) {
    if (!a || !b) { free_node(a); free_node(b); return NULL; }
    int a_zero = vm_diff_number(a, 0), b_zero = vm_diff_number(b, 0);
    int a_one = vm_diff_number(a, 1), b_one = vm_diff_number(b, 1);
    if ((!strcmp(name, "+") && a_zero) || (!strcmp(name, "*") && a_one) ||
        (!strcmp(name, "pow") && b_one)) {
        if (!strcmp(name, "pow")) { free_node(b); return a; }
        free_node(a);
        return b;
    }
    if ((!strcmp(name, "+") && b_zero) || (!strcmp(name, "-") && b_zero) ||
        (!strcmp(name, "*") && b_one) || (!strcmp(name, "/") && b_one)) {
        free_node(b);
        return a;
    }
    if (!strcmp(name, "-") && a_zero) {
        free_node(a);
        return vm_diff_unary("-", b);
    }
    if ((!strcmp(name, "*") && (a_zero || b_zero)) ||
        (!strcmp(name, "/") && a_zero) || (!strcmp(name, "pow") && b_zero)) {
        free_node(a);
        free_node(b);
        return vm_eval_int(!strcmp(name, "pow"));
    }
    if (a->type == N_NUMBER && b->type == N_NUMBER &&
        !a->is_char && !b->is_char && !a->is_bignum && !b->is_bignum &&
        (!strcmp(name, "+") || !strcmp(name, "-") || !strcmp(name, "*") ||
         (!strcmp(name, "/") && !b_zero))) {
        double x = a->numval, y = b->numval;
        free_node(a);
        free_node(b);
        double result = !strcmp(name, "+") ? x + y : !strcmp(name, "-") ? x - y :
                        !strcmp(name, "*") ? x * y : x / y;
        return make_inexact_number_node(result);
    }
    if (!strcmp(name, "+") && a->type == N_SYMBOL && b->type == N_SYMBOL &&
        !strcmp(a->symbol, b->symbol)) {
        free_node(b);
        return vm_diff_binary("*", vm_eval_int(2), a);
    }
    Node* n = make_call_node(name);
    if (!n) { free_node(a); free_node(b); return NULL; }
    if (!vm_eval_add(n, a)) { free_node(n); free_node(b); return NULL; }
    if (vm_eval_add(n, b)) return n;
    free_node(n);
    return NULL;
}

static Node* vm_diff_datum(const Node* n, const char* var, unsigned depth);

/* Build a balanced product of copied factors so n-ary symbolic products do
 * not fall through to the old binary-only rule.  vm_diff_binary owns its
 * operands, preserving the VM node lifetime convention used by the existing
 * differentiation rules. */
static Node* vm_diff_product_tree(const Node* n, int start, int count) {
    if (count == 1) return macro_node_deep_copy(n->children[start + 1]);
    int left_count = count / 2;
    Node* left = vm_diff_product_tree(n, start, left_count);
    Node* right = vm_diff_product_tree(n, start + left_count,
                                       count - left_count);
    return vm_diff_binary("*", left, right);
}

static Node* vm_diff_datum(const Node* n, const char* var, unsigned depth) {
    if (!n || depth >= VM_EVAL_DEPTH_LIMIT) return NULL;
    if (n->type == N_SYMBOL) return vm_eval_int(!strcmp(n->symbol, var));
    if (n->type != N_LIST || n->n_children == 0 ||
        n->children[0]->type != N_SYMBOL) return vm_eval_int(0);
    const char* op = n->children[0]->symbol;
    int argc = n->n_children - 1;
    if (!strcmp(op, "lambda") && argc >= 2)
        return vm_diff_datum(n->children[n->n_children - 1], var, depth + 1);
    if (!strcmp(op, "+") && argc >= 2) {
        Node* result = vm_diff_datum(n->children[1], var, depth + 1);
        for (int i = 2; result && i <= argc; ++i)
            result = vm_diff_binary("+", result, vm_diff_datum(n->children[i], var, depth + 1));
        return result;
    }

    const Node* f = argc >= 1 ? n->children[1] : NULL;
    const Node* g = argc >= 2 ? n->children[2] : NULL;
#define DIFF_COPY(x) macro_node_deep_copy(x)
#define DIFF_D(x) vm_diff_datum(x, var, depth + 1)
#define DIFF_B(op, a, b) vm_diff_binary(op, a, b)
#define DIFF_U(op, a) vm_diff_unary(op, a)
#define DIFF_I(x) vm_eval_int(x)
    if (argc == 2 && !strcmp(op, "-")) return DIFF_B("-", DIFF_D(f), DIFF_D(g));
    if (!strcmp(op, "*")) {
        if (argc == 0) return DIFF_I(0); /* d/dx(1) */
        if (argc == 1) return DIFF_D(f);
        if (argc > 2) {
            Node* balanced = vm_diff_product_tree(n, 0, argc);
            Node* result = vm_diff_datum(balanced, var, depth + 1);
            free_node(balanced);
            return result;
        }
        if (f->type == N_SYMBOL && g->type == N_SYMBOL &&
            !strcmp(f->symbol, var) && !strcmp(g->symbol, var))
            return DIFF_B("*", DIFF_I(2), DIFF_COPY(f));
        return DIFF_B("+", DIFF_B("*", DIFF_D(f), DIFF_COPY(g)),
                           DIFF_B("*", DIFF_COPY(f), DIFF_D(g)));
    }
    if (argc == 2 && !strcmp(op, "/"))
        return DIFF_B("/", DIFF_B("-", DIFF_B("*", DIFF_D(f), DIFF_COPY(g)),
                                       DIFF_B("*", DIFF_COPY(f), DIFF_D(g))),
                           DIFF_B("*", DIFF_COPY(g), DIFF_COPY(g)));
    if (argc == 2 && (!strcmp(op, "pow") || !strcmp(op, "expt")) &&
        g->type == N_NUMBER && !g->is_char && !g->is_bignum) {
        Node* exp = g->is_int && g->ival != INT64_MIN
            ? DIFF_I(g->ival - 1) : make_inexact_number_node(g->numval - 1);
        return DIFF_B("*", DIFF_B("*", DIFF_COPY(g), DIFF_B("pow", DIFF_COPY(f), exp)), DIFF_D(f));
    }
    if (argc != 1) return DIFF_I(0);
    if (!strcmp(op, "sin")) return DIFF_B("*", DIFF_U("cos", DIFF_COPY(f)), DIFF_D(f));
    if (!strcmp(op, "cos")) return DIFF_B("*", DIFF_U("-", DIFF_U("sin", DIFF_COPY(f))), DIFF_D(f));
    if (!strcmp(op, "exp")) return DIFF_B("*", DIFF_U("exp", DIFF_COPY(f)), DIFF_D(f));
    if (!strcmp(op, "log")) return DIFF_B("/", DIFF_D(f), DIFF_COPY(f));
    if (!strcmp(op, "sqrt"))
        return DIFF_B("/", DIFF_D(f), DIFF_B("*", DIFF_I(2), DIFF_U("sqrt", DIFF_COPY(f))));
    if (!strcmp(op, "tan"))
        return DIFF_B("*", DIFF_B("/", DIFF_I(1),
            DIFF_B("pow", DIFF_U("cos", DIFF_COPY(f)), DIFF_I(2))), DIFF_D(f));
    if (!strcmp(op, "asin") || !strcmp(op, "acos"))
        return DIFF_B("*", DIFF_B("/", DIFF_I(!strcmp(op, "asin") ? 1 : -1),
            DIFF_U("sqrt", DIFF_B("-", DIFF_I(1), DIFF_B("pow", DIFF_COPY(f), DIFF_I(2))))),
            DIFF_D(f));
    if (!strcmp(op, "atan"))
        return DIFF_B("*", DIFF_B("/", DIFF_I(1),
            DIFF_B("+", DIFF_I(1), DIFF_B("pow", DIFF_COPY(f), DIFF_I(2)))), DIFF_D(f));
    if (!strcmp(op, "sinh") || !strcmp(op, "cosh"))
        return DIFF_B("*", DIFF_U(!strcmp(op, "sinh") ? "cosh" : "sinh", DIFF_COPY(f)), DIFF_D(f));
    if (!strcmp(op, "tanh"))
        return DIFF_B("*", DIFF_B("/", DIFF_I(1),
            DIFF_B("pow", DIFF_U("cosh", DIFF_COPY(f)), DIFF_I(2))), DIFF_D(f));
    if (!strcmp(op, "abs"))
        return DIFF_B("*", DIFF_B("/", DIFF_COPY(f), DIFF_U("abs", DIFF_COPY(f))), DIFF_D(f));
    if (!strcmp(op, "erf"))
        return DIFF_B("*", DIFF_B("*", make_inexact_number_node(1.1283791670955126),
            DIFF_U("exp", DIFF_U("-", DIFF_B("pow", DIFF_COPY(f), DIFF_I(2))))), DIFF_D(f));
#undef DIFF_COPY
#undef DIFF_D
#undef DIFF_B
#undef DIFF_U
#undef DIFF_I
    return vm_eval_int(0);
}

/* Call before general builtin lowering, after lexical rebinding is known. */
static int vm_eval_ad_lower(FuncChunk* c, Node* node) {
    Node* head = node->children[0];
    if (head->type != N_SYMBOL || vm_head_user_rebound(c, head)) return 0;
    int argc = node->n_children - 1;
    if (is_sym(head, "diff")) {
        Node* variable = argc == 2 ? node->children[2] : NULL;
        if (variable && is_quoted_symbol(variable)) variable = variable->children[1];
        if (!variable || variable->type != N_SYMBOL) {
            vm_compile_error("diff requires an expression and a variable identifier", NULL);
            chunk_emit(c, OP_NIL, 0);
        } else if (is_quoted_symbol(node->children[1]) ||
                   (node->children[1]->type == N_LIST && node->children[1]->n_children > 0 &&
                    is_sym(node->children[1]->children[0], "quote"))) {
            chunk_emit(c, OP_NATIVE_CALL, VM_DIFF_QUOTED);
        } else {
            Node* result = vm_diff_datum(node->children[1], variable->symbol, 0);
            if (!result) vm_compile_error("diff: expression could not be differentiated", NULL);
            compile_quote(c, result);
            free_node(result);
        }
        return 1;
    }

    int fid = 0;
    if (is_sym(head, "directional-derivative") && argc == 3) fid = VM_DIRECTIONAL_EVAL;
    if (is_sym(head, "laplacian") && argc == 2) fid = VM_LAPLACIAN_EVAL;
    for (int i = 0; i < 4 && !fid; ++i)
        if (!strcmp(head->symbol, vm_env_names[i])) fid = VM_EVAL + i;
    if (!fid && is_sym(head, "current-environment")) fid = VM_CURRENT_ENV;
    if (!fid) return 0;

    int locals = c->n_locals;
    compile_operands_tracked(c, node, 1, argc);
    c->n_locals = locals;
    if (fid <= VM_NULL_ENV)
        chunk_emit(c, OP_CONST, chunk_add_const(c, INT_VAL(argc)));
    chunk_emit(c, OP_NATIVE_CALL, fid);
    return 1;
}
