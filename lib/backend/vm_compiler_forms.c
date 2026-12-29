/*
 * vm_compiler_forms.c — Special-form compilers for the Eshkol bytecode VM
 * (define-record-type, guard, delay, letrec, define, set!, do, lambda, case-lambda).
 *
 * Included by lib/backend/vm_compiler.c inside the unity VM build.
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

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
    int body_tail = tail && c->function_name != NULL;
    c->guard_self_tail_only = body_tail;
    if (body_tail && vm_guard_is_collapsible(c, clause_list))
        c->guard_pop_on_self_tail++;
    /* A guard body is a lexical body just like let/lambda: internal defines
     * stay live for later body forms, then are removed while preserving the
     * body's result. Merely suppressing POP for a define leaves those locals
     * between an enclosing call's callee/arguments and makes the subsequent
     * CALL read a local value as its function (SW-86b). */
    int saved_body_locals = c->n_locals;
    c->scope_depth++;
    vm_compile_scope_body(c, node, 2, saved_body_locals, body_tail);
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
            // Keep the actual stack slot and its boxing decision, but no
            // pending name may shadow an outer value or a syntax binding.
            const int slot = add_local(c, vname);
            if (slot < 0) {
                vm_compile_error("cannot allocate parallel let binding", vname);
                c->n_locals = saved_locals;
                free(body_nodes);
                --c->scope_depth;
                return;
            }
            c->locals[slot].boxed = box;
            c->locals[slot].compiler_temporary = 1;
        }
    }
    // All the value expressions have been compiled in the outer scope.
    for (int i = saved_locals; i < c->n_locals; ++i)
        c->locals[i].compiler_temporary = 0;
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
            for (int li = c->n_locals - 1; li >= 0; li--) {
                if (c->locals[li].slot == redef_slot && c->locals[li].predeclared_definition == 2) {
                    c->locals[li].predeclared_definition = 1;
                    break;
                }
            }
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
            for (int li = c->n_locals - 1; li >= 0; li--) {
                if (c->locals[li].slot == func_slot && c->locals[li].predeclared_definition == 2) {
                    c->locals[li].predeclared_definition = 1;
                    break;
                }
            }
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

/* VmCaseBuilder typedef lives in vm_compiler.c */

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

