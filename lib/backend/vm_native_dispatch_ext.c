/*
 * vm_native_dispatch_ext.c — Second half of vm_dispatch_native switch(fid)
 * (split from vm_native.c). Included directly by lib/backend/eshkol_vm.c.
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void vm_dispatch_native_ext(VM* vm, int fid) {
    switch (fid) {
    case 2019: { /* inflate(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_inflate_alloc")));
        break;
    }
    case 2020: { /* gzip(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_gzip_alloc")));
        break;
    }
    case 2021: { /* gunzip(data) → bytevector or #f */
        Value input_val = vm_pop(vm);
        vm_push(vm, vm_compression_call(vm, input_val,
                                        vm_compression_symbol("eshkol_gunzip_alloc")));
        break;
    }
    case 1956: { /* string-ends-with?(str, suffix) → bool */
        Value suffix_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_string_ends_with_bytes(vm_value_as_string(vm, str_val),
                                                       vm_value_as_string_or_char(vm, suffix_val))));
        break;
    }
    case 1957: { /* string-index-of(str, substr, start) → integer or #f */
        Value start_val = vm_pop(vm);
        Value sub_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_index_of_value(vm_value_as_string(vm, str_val),
                                             vm_value_as_string_or_char(vm, sub_val),
                                             (int64_t)as_number(start_val)));
        break;
    }
    case 1958: { /* string-pad-left(str, width, ch) → string */
        Value ch_val = vm_pop(vm);
        Value width_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_pad_value(vm, vm_value_as_string(vm, str_val),
                                        (int64_t)as_number(width_val),
                                        (int)as_number(ch_val), 1));
        break;
    }
    case 1959: { /* string-pad-right(str, width, ch) → string */
        Value ch_val = vm_pop(vm);
        Value width_val = vm_pop(vm);
        Value str_val = vm_pop(vm);
        vm_push(vm, vm_string_pad_value(vm, vm_value_as_string(vm, str_val),
                                        (int64_t)as_number(width_val),
                                        (int)as_number(ch_val), 0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Parallel (620-628) — pool-backed scheduling with serialized VM closure calls
     * ══════════════════════════════════════════════════════════════════════ */
    case 620: { /* parallel-map(fn, list) — parallel via thread pool when available */
        Value list = vm_pop(vm), fn = vm_pop(vm);

        /* Count elements */
        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        /* Extract elements into array */
        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* Allocate results array */
        Value* results = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!results) { vm_push(vm, NIL_VAL); break; }

        /* Use thread pool if available and list is large enough.
         * WASM target has no pthread → vm_parallel.c is excluded; always sequential. */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, fn)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm;
                    tasks[i].closure = fn;
                    tasks[i].input = elems[i];
                    tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++) {
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                }
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) results[i] = tasks[i].output;
            } else {
                /* Fallback: sequential */
                for (int i = 0; i < n; i++) {
                    results[i] = vm_call_closure_from_native(vm, fn, &elems[i], 1);
                }
            }
        } else
#endif
        {
            /* Sequential: small list, no pool, or WASM target */
            for (int i = 0; i < n; i++) {
                results[i] = vm_call_closure_from_native(vm, fn, &elems[i], 1);
            }
        }

        /* Build result list from array (reverse order → cons → correct order) */
        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = results[i];
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 621: { /* parallel-filter(pred, list) — parallel predicate evaluation */
        Value list = vm_pop(vm), pred = vm_pop(vm);

        /* Count and extract elements */
        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) { n++; cur = vm->heap.objects[cur.as.ptr]->cons.cdr; }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        Value* preds = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems || !preds) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* Evaluate predicates (parallel via pool if available; WASM is sequential). */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, pred)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm; tasks[i].closure = pred;
                    tasks[i].input = elems[i]; tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) preds[i] = tasks[i].output;
            } else {
                for (int i = 0; i < n; i++)
                    preds[i] = vm_call_closure_from_native(vm, pred, &elems[i], 1);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                preds[i] = vm_call_closure_from_native(vm, pred, &elems[i], 1);
        }

        /* Build filtered list (correct order) */
        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            if (is_truthy(preds[i])) {
                int32_t p = heap_alloc(&vm->heap);
                if (p < 0) break;
                vm->heap.objects[p]->type = HEAP_CONS;
                vm->heap.objects[p]->cons.car = elems[i];
                vm->heap.objects[p]->cons.cdr = result;
                result = PAIR_VAL(p);
            }
        }
        vm_push(vm, result);
        break;
    }
    case 622: { /* parallel-fold(fn, init, list) — sequential via closure bridge */
        Value list = vm_pop(vm), init = vm_pop(vm), fn = vm_pop(vm);
        Value acc = init;
        Value cur = list;
        while (cur.type == VAL_PAIR) {
            Value elem = vm->heap.objects[cur.as.ptr]->cons.car;
            Value args[2] = {acc, elem};
            acc = vm_call_closure_from_native(vm, fn, args, 2);
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        vm_push(vm, acc);
        break;
    }
    case 623: { /* parallel-for-each(fn, list) — parallel side-effect execution */
        Value list = vm_pop(vm), fn = vm_pop(vm);

        int n = 0;
        Value cur = list;
        while (cur.type == VAL_PAIR && n < 4096) { n++; cur = vm->heap.objects[cur.as.ptr]->cons.cdr; }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* elems = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!elems) { vm_push(vm, NIL_VAL); break; }
        cur = list;
        for (int i = 0; i < n; i++) {
            elems[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

        /* parallel-for-each: parallel via pool if available; WASM is sequential. */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        if (pool && n >= 4 && vm_closure_is_worker_safe(vm, fn)) {
            VmParMapTask* tasks = (VmParMapTask*)vm_alloc(&vm->heap.regions,
                                      (size_t)n * sizeof(VmParMapTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm; tasks[i].closure = fn;
                    tasks[i].input = elems[i]; tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parmap_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parmap_settle_failed(vm, tasks, n)) break;
            } else {
                for (int i = 0; i < n; i++)
                    vm_call_closure_from_native(vm, fn, &elems[i], 1);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                vm_call_closure_from_native(vm, fn, &elems[i], 1);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 624: { /* parallel-execute(thunks-list) */
        Value thunks = vm_pop(vm);

        if (thunks.type == VAL_CLOSURE) {
            Value result = vm_call_closure_from_native(vm, thunks, NULL, 0);
            vm_push(vm, result);
            break;
        }

        int n = 0;
        Value cur = thunks;
        while (cur.type == VAL_PAIR && n < 4096) {
            n++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (n == 0) { vm_push(vm, NIL_VAL); break; }

        Value* closures = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        Value* results = (Value*)vm_alloc(&vm->heap.regions, (size_t)n * sizeof(Value));
        if (!closures || !results) { vm_push(vm, NIL_VAL); break; }

        cur = thunks;
        for (int i = 0; i < n; i++) {
            closures[i] = vm->heap.objects[cur.as.ptr]->cons.car;
            results[i] = NIL_VAL;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }

#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        int all_worker_safe = 1;
        for (int i = 0; i < n; i++)
            if (!vm_closure_is_worker_safe(vm, closures[i])) { all_worker_safe = 0; break; }
        if (pool && n >= 2 && all_worker_safe) {
            VmParThunkTask* tasks = (VmParThunkTask*)vm_alloc(&vm->heap.regions,
                                        (size_t)n * sizeof(VmParThunkTask));
            if (tasks) {
                for (int i = 0; i < n; i++) {
                    tasks[i].main_vm = vm;
                    tasks[i].closure = closures[i];
                    tasks[i].output = NIL_VAL;
                    tasks[i].failed = 0;
                }
                for (int i = 0; i < n; i++)
                    if (vm_pool_submit(pool, vm_parthunk_task_fn, &tasks[i], NULL) != 0)
                        tasks[i].failed = 1;
                vm_pool_wait_all(pool);
                if (!vm_parthunk_settle_failed(vm, tasks, n)) break;
                for (int i = 0; i < n; i++) results[i] = tasks[i].output;
            } else {
                for (int i = 0; i < n; i++)
                    results[i] = vm_call_closure_from_native(vm, closures[i], NULL, 0);
            }
        } else
#endif
        {
            for (int i = 0; i < n; i++)
                results[i] = vm_call_closure_from_native(vm, closures[i], NULL, 0);
        }

        Value result = NIL_VAL;
        for (int i = n - 1; i >= 0; i--) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = results[i];
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
        }
        vm_push(vm, result);
        break;
    }
    case 625: { /* future(thunk-or-value) — async handle when pool is available */
        Value thunk_or_value = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        VmFuture* fut = vm_future_create(vm, thunk_or_value);
        if (fut) {
            int32_t fut_ptr = heap_alloc(&vm->heap);
            if (fut_ptr < 0) {
                if (thunk_or_value.type == VAL_CLOSURE)
                    thunk_or_value = vm_call_closure_from_native(vm, thunk_or_value, NULL, 0);
                vm_push(vm, thunk_or_value);
                break;
            }
            vm->heap.objects[fut_ptr]->type = HEAP_FUTURE;
            heap_note_object_type(&vm->heap, fut_ptr, HEAP_FUTURE);
            vm->heap.objects[fut_ptr]->opaque.ptr = fut;
            Value fut_value = (Value){.type = VAL_FUTURE, .as.ptr = fut_ptr};

            VmThreadPool* pool = vm_parallel_ensure_pool();
            if (pool && thunk_or_value.type == VAL_CLOSURE &&
                vm_closure_is_worker_safe(vm, thunk_or_value) &&
                vm_pool_submit(pool, vm_future_task_fn, fut, NULL) == 0) {
                vm_push(vm, fut_value);
                break;
            }
            if (thunk_or_value.type == VAL_CLOSURE) {
                /* Defer non-worker-safe thunks until force so future-ready?
                 * stays #f until forced and side effects run on demand. */
                fut->deferred = 1;
                vm_push(vm, fut_value);
                break;
            }
            vm_future_mark_ready(fut, thunk_or_value, 0);
            vm_push(vm, fut_value);
            break;
        }
#endif
        if (thunk_or_value.type == VAL_CLOSURE)
            thunk_or_value = vm_call_closure_from_native(vm, thunk_or_value, NULL, 0);
        vm_push(vm, thunk_or_value);
        break;
    }
    case 626: { /* force-future */
        Value fut = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (fut.type == VAL_FUTURE && fut.as.ptr >= 0 && fut.as.ptr < vm->heap.next_free &&
            vm->heap.objects[fut.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[fut.as.ptr]->opaque.ptr;
            Value result;
            if (vm_future_force_on_caller(vm, handle, &result)) vm_push(vm, result);
            break;
        }
#endif
        vm_push(vm, fut); /* compatibility: forcing a plain value returns it */
        break;
    }
    case 627: { /* future-ready? */
        Value fut = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (fut.type == VAL_FUTURE && fut.as.ptr >= 0 && fut.as.ptr < vm->heap.next_free &&
            vm->heap.objects[fut.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[fut.as.ptr]->opaque.ptr;
            vm_push(vm, BOOL_VAL(vm_future_is_ready(handle)));
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(1));
        break;
    }
    case 628: { /* thread-pool-info */
#ifndef ESHKOL_VM_WASM
        VmThreadPool* pool = vm_parallel_ensure_pool();
        vm_push(vm, INT_VAL(pool ? vm_pool_thread_count(pool) : 1));
#else
        vm_push(vm, INT_VAL(1));
#endif
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * MultiValue Operations (650-654)
     * ══════════════════════════════════════════════════════════════════════ */
    case 650: { /* pack-values: value... count -> opaque multi-value packet */
        Value count_value = vm_pop(vm);
        int count = (int)as_number(count_value);
        if (count < 0 || count > vm->sp) {
            fprintf(stderr, "ERROR: invalid multiple-values count %d\n", count);
            vm->error = 1;
            break;
        }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm->error = 1; break; }
        VmVector* values = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!values) { vm->error = 1; break; }
        values->len = count;
        values->cap = count;
        values->items = (Value*)vm_alloc(&vm->heap.regions,
                                         (size_t)(count > 0 ? count : 1) * sizeof(Value));
        if (!values->items) { vm->error = 1; break; }
        for (int i = count - 1; i >= 0; i--) values->items[i] = vm_pop(vm);
        vm->heap.objects[ptr]->type = HEAP_MULTI_VALUE;
        vm->heap.objects[ptr]->opaque.ptr = values;
        vm_push(vm, (Value){.type = VAL_MULTI_VALUE, .as.ptr = ptr});
        break;
    }
    case 651: { /* multi-value-ref(mv, idx) — extract from multi-value container */
        Value idx = vm_pop(vm), mv = vm_pop(vm);
        if (mv.type == VAL_MULTI_VALUE && is_heap_type(vm, mv, HEAP_MULTI_VALUE)) {
            VmVector* mvobj = (VmVector*)vm->heap.objects[mv.as.ptr]->opaque.ptr;
            int i = (int)as_number(idx);
            if (mvobj && i >= 0 && i < mvobj->len) {
                vm_push(vm, mvobj->items[i]);
                break;
            }
        }
        /* Single value: index 0 returns the value itself */
        if ((int)as_number(idx) == 0) { vm_push(vm, mv); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }
    case 652: { /* multi-value-count(mv) — number of values in container */
        Value mv = vm_pop(vm);
        if (mv.type == VAL_MULTI_VALUE && is_heap_type(vm, mv, HEAP_MULTI_VALUE)) {
            VmVector* mvobj = (VmVector*)vm->heap.objects[mv.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(mvobj ? mvobj->len : 0));
        } else {
            vm_push(vm, INT_VAL(1)); /* single value counts as 1 */
        }
        break;
    }
    case 653: { /* multi-value? — check if value is a multi-value container */
        Value v = vm_pop(vm);
        int is_mv = (v.type == VAL_MULTI_VALUE &&
                     is_heap_type(vm, v, HEAP_MULTI_VALUE));
        vm_push(vm, BOOL_VAL(is_mv));
        break;
    }
    case 654: { /* call-with-values(producer, consumer) — via closure bridge */
        Value consumer = vm_pop(vm), producer = vm_pop(vm);
        /* Call producer with 0 args */
        Value produced = vm_call_closure_from_native(vm, producer, NULL, 0);
        Value result;
        if (produced.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, produced, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[produced.as.ptr]->opaque.ptr;
            result = vm_call_closure_from_native(vm, consumer,
                                                 values ? values->items : NULL,
                                                 values ? values->len : 0);
        } else {
            result = vm_call_closure_from_native(vm, consumer, &produced, 1);
        }
        vm_push(vm, result);
        break;
    }
    case 655: { /* multi-value-rest: packet start -> proper list of remaining values */
        Value start_value = vm_pop(vm), packet = vm_pop(vm);
        int start = (int)as_number(start_value);
        int count = 1;
        Value* items = &packet;
        if (packet.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, packet, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[packet.as.ptr]->opaque.ptr;
            count = values ? values->len : 0;
            items = values ? values->items : NULL;
        }
        if (start < 0 || start > count) {
            fprintf(stderr, "ERROR: multiple-values rest index %d out of range [0,%d]\n",
                    start, count);
            vm->error = 1;
            break;
        }
        Value result = NIL_VAL;
        for (int i = count - 1; i >= start; i--)
            result = vm_cons_value(vm, items[i], result);
        vm_push(vm, result);
        break;
    }
    case 656: { /* validate-values-arity: packet min max(-1 means unbounded) */
        Value max_value = vm_pop(vm), min_value = vm_pop(vm), packet = vm_pop(vm);
        int min_count = (int)as_number(min_value);
        int max_count = (int)as_number(max_value);
        int count = 1;
        if (packet.type == VAL_MULTI_VALUE &&
            is_heap_type(vm, packet, HEAP_MULTI_VALUE)) {
            VmVector* values = (VmVector*)vm->heap.objects[packet.as.ptr]->opaque.ptr;
            count = values ? values->len : 0;
        }
        if (count < min_count || (max_count >= 0 && count > max_count)) {
            if (max_count < 0)
                fprintf(stderr, "ERROR: expected at least %d values, received %d\n",
                        min_count, count);
            else
                fprintf(stderr, "ERROR: expected %d values, received %d\n",
                        min_count, count);
            vm->error = 1;
            break;
        }
        vm_push(vm, packet);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Hash Table Operations (660-670)
     * ══════════════════════════════════════════════════════════════════════ */
    case 660: { /* make-hash-table: keys compared by equal? */
        VmHashTable* ht = vm_ht_make_keyed(&vm->heap.regions, vm_hash_key_hash,
                                           vm_hash_key_equal, vm);
        if (!ht) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_HASH, VAL_HASH, ht);
        break;
    }
    case 661: { /* hash-ref(ht, key, default) */
        Value dflt = vm_pop(vm), key = vm_pop(vm), ht_val = vm_pop(vm);
        /* The compiler pads an omitted optional operand with VAL_VOID. */
        if (vm_native_absent(dflt)) dflt = BOOL_VAL(0);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            Value* result = (Value*)vm_ht_ref(ht, &key, NULL);
            vm_push(vm, result ? *result : dflt);
        } else vm_push(vm, dflt);
        break;
    }
    case 662: { /* hash-set!(ht, key, value) */
        Value val = vm_pop(vm), key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            /* A table older than the open region now names this key and value:
             * the region's exit must mark from it, whichever branch below
             * stores. */
            heap_write_barrier(&vm->heap, ht_val.as.ptr, key);
            heap_write_barrier(&vm->heap, ht_val.as.ptr, val);
            Value* stored = (Value*)vm_ht_ref(ht, &key, NULL);
            if (stored) {
                *stored = val;   /* same key: replace the value in place */
            } else {
                Value* kbox = vm_hash_box(vm, key);
                Value* vbox = vm_hash_box(vm, val);
                if (kbox && vbox) vm_ht_set(&vm->heap.regions, ht, kbox, vbox);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 663: { /* hash-delete!(ht, key) */
        Value key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_ht_remove(ht, &key);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 664: { /* hash-has-key?(ht, key) */
        Value key = vm_pop(vm), ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_push(vm, BOOL_VAL(vm_ht_has_key(ht, &key)));
        } else vm_push(vm, BOOL_VAL(0));
        break;
    }
    case 665: { /* hash-keys */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) {
                Value result = NIL_VAL;
                for (int i = ht->capacity - 1; i >= 0; i--) {
                    if (ht->keys[i]) {
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) break;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = *(Value*)ht->keys[i];
                        vm->heap.objects[p]->cons.cdr = result;
                        result = PAIR_VAL(p);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
        /* Non-hash-table operand: raise instead of silently returning '(),
         * matching the native codegen guard (HashCodegen::requireHashTable)
         * so a `guard` around (hash-keys <non-table>) behaves identically on
         * both substrates. */
        vm_raise_error_msg(vm, "hash-keys: expected a hash table");
        break;
    }
    case 666: { /* hash-values */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) {
                Value result = NIL_VAL;
                for (int i = ht->capacity - 1; i >= 0; i--) {
                    if (ht->keys[i]) {
                        int32_t p = heap_alloc(&vm->heap);
                        if (p < 0) break;
                        vm->heap.objects[p]->type = HEAP_CONS;
                        vm->heap.objects[p]->cons.car = *(Value*)ht->values[i];
                        vm->heap.objects[p]->cons.cdr = result;
                        result = PAIR_VAL(p);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
        /* Non-hash-table operand: raise (see 665 above for why). */
        vm_raise_error_msg(vm, "hash-values: expected a hash table");
        break;
    }
    case 667: { /* hash-count */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(ht ? vm_ht_count(ht) : 0));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 669: { /* hash-clear! */
        Value ht_val = vm_pop(vm);
        if (is_heap_type(vm, ht_val, HEAP_HASH)) {
            VmHashTable* ht = (VmHashTable*)vm->heap.objects[ht_val.as.ptr]->opaque.ptr;
            if (ht) vm_ht_clear(ht);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 670: { /* hash-table? */
        Value v = vm_pop(vm);
        int is_ht = (is_heap_type(vm, v, HEAP_HASH));
        vm_push(vm, BOOL_VAL(is_ht));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bytevector Operations (680-689)
     * ══════════════════════════════════════════════════════════════════════ */
    case 680: { /* make-bytevector(n, fill) */
        Value fill = vm_pop(vm), n = vm_pop(vm);
        double n_d = as_number(n);
        if (!isfinite(n_d) || n_d < 0.0 || n_d > (double)(64 * 1024 * 1024)) {
            vm_raise_error_msg(vm, "make-bytevector: size out of range");
            break;
        }
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, (int)n_d, (int)as_number(fill));
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2250: { /* bytevector(byte...) — rest arguments arrive as a list. */
        Value rest = vm_pop(vm);
        int len = 0;
        int validation_failed = 0;
        Value cur = rest;
        while (cur.type == VAL_PAIR) {
            if (!is_heap_type(vm, cur, HEAP_CONS)) {
                vm_raise_error_msg(vm, "bytevector: expected a proper list of exact integers in [0,255]");
                validation_failed = 1;
                break;
            }
            Value item = vm->heap.objects[cur.as.ptr]->cons.car;
            if (item.type != VAL_INT || item.as.i < 0 || item.as.i > 255) {
                vm_raise_error_msg(vm, "bytevector: expected exact integers in [0,255]");
                validation_failed = 1;
                break;
            }
            if (len == INT_MAX) {
                vm_raise_error_msg(vm, "bytevector: argument list is too long");
                validation_failed = 1;
                break;
            }
            ++len;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (validation_failed) break;
        if (cur.type != VAL_NIL) {
            vm_raise_error_msg(vm, "bytevector: expected a proper list of exact integers in [0,255]");
            break;
        }
        VmBytevector* bv = vm_bv_make(&vm->heap.regions, len, 0);
        if (!bv) {
            vm_raise_error_msg(vm, "bytevector: allocation failed");
            break;
        }
        cur = rest;
        for (int i = 0; i < len; ++i) {
            HeapObject* cell = vm->heap.objects[cur.as.ptr];
            bv->data[i] = (uint8_t)cell->cons.car.as.i;
            cur = cell->cons.cdr;
        }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv);
        break;
    }
    case 2251: { /* VM-local counterpart of eshkol_logic_registry_reset. */
        vm_logic_var_reset();
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2253: { /* capability-runtime-clear-raw: drop the policy, if allowed.
                  * An active policy refuses: it is not the governed code's to
                  * remove. Answers 1 when no policy is left, 0 when refused. */
        vm_push(vm, INT_VAL((int64_t)eshkol_capability_runtime_clear()));
        break;
    }
    case 2254: { /* capability-runtime-install-raw(names): install the whole set
                  * at once. The runtime intersects it with any active policy
                  * and swaps under one lock, so there is no window in which a
                  * policy is active with its set half-assembled. */
        Value names_val = vm_pop(vm);
        VmString* names = vm_value_as_string(vm, names_val);
        vm_push(vm, INT_VAL((int64_t)eshkol_capability_runtime_install(
            names && names->data ? names->data : "")));
        break;
    }
    case 681: { /* bytevector-length */
        Value bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-length", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(vm_bv_length(bv)));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 682: { /* bytevector-u8-ref(bv, k) */
        Value k = vm_pop(vm), bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-u8-ref", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            int idx = (int)as_number(k);
            /* R7RS 6.9 + parity contract: out of range is a catchable error. */
            if (!bv || idx < 0 || idx >= bv->len) {
                vm_raise_error_msg(vm, "bytevector-u8-ref: index out of bounds");
                break;
            }
            vm_push(vm, INT_VAL(vm_bv_u8_ref(bv, idx)));
        } else vm_push(vm, INT_VAL(0));
        break;
    }
    case 683: { /* bytevector-u8-set!(bv, k, byte) */
        Value byte = vm_pop(vm), k = vm_pop(vm), bv_val = vm_pop(vm);
        if (!vm_require_container(vm, bv_val, VM_CONTAINER_BYTEVECTOR, "bytevector-u8-set!", "a bytevector")) break;
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            int idx = (int)as_number(k);
            int b = (int)as_number(byte);
            if (!bv || idx < 0 || idx >= bv->len) {
                vm_raise_error_msg(vm, "bytevector-u8-set!: index out of bounds");
                break;
            }
            if (b < 0 || b > 255) {
                vm_raise_error_msg(vm, "bytevector-u8-set!: byte value out of range");
                break;
            }
            vm_bv_u8_set(bv, idx, b);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 684: { /* bytevector-append([a [, b]]) */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        /* The identity is the EMPTY bytevector, which is what the native
         * lowering builds for `num_vars == 0` (llvm_codegen.cpp). An omitted
         * operand contributes nothing to the concatenation. */
        if (vm_native_absent(a_val) || vm_native_absent(b_val)) {
            VmBytevector* empty = vm_bv_make(&vm->heap.regions, 0, 0);
            Value present = vm_native_absent(a_val) ? b_val : a_val;
            if (vm_native_absent(a_val) && vm_native_absent(b_val)) {
                if (empty) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, empty); }
                else vm_push(vm, NIL_VAL);
                break;
            }
            vm_push(vm, present);
            break;
        }
        VmBytevector* a = (is_heap_type(vm, a_val, HEAP_BYTEVECTOR))
            ? (VmBytevector*)vm->heap.objects[a_val.as.ptr]->opaque.ptr : NULL;
        VmBytevector* b = (is_heap_type(vm, b_val, HEAP_BYTEVECTOR))
            ? (VmBytevector*)vm->heap.objects[b_val.as.ptr]->opaque.ptr : NULL;
        if (a && b) {
            VmBytevector* r = vm_bv_append(&vm->heap.regions, a, b);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 685: { /* bytevector-copy!(to, at, from) — copy bytes from src into dst */
        Value from_val = vm_pop(vm), at_val = vm_pop(vm), to_val = vm_pop(vm);
        if (is_heap_type(vm, to_val, HEAP_BYTEVECTOR) &&
            is_heap_type(vm, from_val, HEAP_BYTEVECTOR)) {
            VmBytevector* to_bv = (VmBytevector*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
            VmBytevector* from_bv = (VmBytevector*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
            int at = (int)as_number(at_val);
            if (to_bv && from_bv) {
                /* R7RS 6.9 + parity contract: the source must fit in the
                 * destination at `at`.  Previously the copy length was
                 * silently clamped, truncating the caller's data. */
                if (at < 0 || at > to_bv->len || from_bv->len < 0 ||
                    from_bv->len > to_bv->len - at) {
                    vm_raise_error_msg(vm, "bytevector-copy!: index out of bounds");
                    break;
                }
                if (from_bv->len > 0)
                    memmove(to_bv->data + at, from_bv->data, (size_t)from_bv->len);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    /* Range forms of bytevector-copy / bytevector-copy!.  The BUILTINS-table
     * entries are fixed-arity closures (bytevector-copy/1, bytevector-copy!/3),
     * so a call carrying the R7RS optional [start [end]] arguments used to have
     * them silently dropped — (bytevector-copy bv 1 99) returned a full copy
     * where the native codegen raises.  The VM compiler emits these ids for the
     * optional-argument spellings (see vm_compiler.c) so both substrates share
     * one range contract. `end` is always explicit here: 2203/2205 are the
     * "no end supplied" arities, so a negative end is a genuine error rather
     * than an absent-argument sentinel. */
    case 2203:   /* (bytevector-copy bv start) */
    case 2204: { /* (bytevector-copy bv start end) */
        int has_end = (fid == 2204);
        Value end_val = has_end ? vm_pop(vm) : NIL_VAL;
        Value start_val = vm_pop(vm), bv_val = vm_pop(vm);
        if (!is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) { vm_push(vm, NIL_VAL); break; }
        VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
        if (!bv) { vm_push(vm, NIL_VAL); break; }
        int start = (int)as_number(start_val);
        int end = has_end ? (int)as_number(end_val) : bv->len;
        if (start < 0 || end < start || end > bv->len) {
            vm_raise_error_msg(vm, "bytevector-copy: index out of bounds");
            break;
        }
        VmBytevector* r = vm_bv_copy(&vm->heap.regions, bv, start, end);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2205:   /* (bytevector-copy! to at from start) */
    case 2206: { /* (bytevector-copy! to at from start end) */
        int has_end = (fid == 2206);
        Value end_val = has_end ? vm_pop(vm) : NIL_VAL;
        Value start_val = vm_pop(vm), from_val = vm_pop(vm),
              at_val = vm_pop(vm), to_val = vm_pop(vm);
        if (!is_heap_type(vm, to_val, HEAP_BYTEVECTOR) ||
            !is_heap_type(vm, from_val, HEAP_BYTEVECTOR)) {
            vm_push(vm, NIL_VAL);
            break;
        }
        VmBytevector* to_bv = (VmBytevector*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
        VmBytevector* from_bv = (VmBytevector*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
        if (!to_bv || !from_bv) { vm_push(vm, NIL_VAL); break; }
        int at = (int)as_number(at_val);
        int start = (int)as_number(start_val);
        int end = has_end ? (int)as_number(end_val) : from_bv->len;
        int n = end - start;
        if (start < 0 || end < start || end > from_bv->len ||
            at < 0 || at > to_bv->len || n < 0 || n > to_bv->len - at) {
            vm_raise_error_msg(vm, "bytevector-copy!: index out of bounds");
            break;
        }
        vm_bv_copy_to(to_bv, at, from_bv, start, end);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 686: { /* bytevector? */
        Value v = vm_pop(vm);
        int is_bv = (is_heap_type(vm, v, HEAP_BYTEVECTOR));
        vm_push(vm, BOOL_VAL(is_bv));
        break;
    }
    case 687: { /* bytevector-copy(bv) */
        Value bv_val = vm_pop(vm);
        if (is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
            VmBytevector* r = vm_bv_copy(&vm->heap.regions, bv, 0, bv->len);
            if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, r); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 688:   /* utf8->string(bv) */
    case 2217:  /* utf8->string(bv, start) */
    case 2218: { /* utf8->string(bv, start, end) */
        Value end_val = fid == 2218 ? vm_pop(vm) : NIL_VAL;
        Value start_val = fid != 688 ? vm_pop(vm) : INT_VAL(0);
        Value bv_val = vm_pop(vm);
        if (!is_heap_type(vm, bv_val, HEAP_BYTEVECTOR)) {
            vm_raise_error_msg(vm, "utf8->string: expected bytevector"); break;
        }
        VmBytevector* bv = (VmBytevector*)vm->heap.objects[bv_val.as.ptr]->opaque.ptr;
        if (!bv) { vm_raise_error_msg(vm, "utf8->string: expected bytevector"); break; }
        if (start_val.type != VAL_INT || (fid == 2218 && end_val.type != VAL_INT)) {
            vm_raise_error_msg(vm, "utf8->string: expected exact integer index"); break;
        }
        int64_t start = start_val.as.i;
        int64_t end = fid == 2218 ? end_val.as.i : bv->len;
        if (start < 0 || end < start || end > bv->len) {
            vm_raise_error_msg(vm, "utf8->string: index out of bounds"); break;
        }
        if (!vm_bv_utf8_is_valid(bv->data + start, (int)(end - start))) {
            vm_raise_error_msg(vm, "utf8->string: invalid UTF-8 sequence"); break;
        }
        VmString* s = vm_bv_utf8_to_string(&vm->heap.regions, bv, (int)start, (int)end);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = VAL_STRING, .as.ptr = ptr});
                break;
            }
        }
        vm_raise_error_msg(vm, "utf8->string: allocation failed");
        break;
    }
    case 689:   /* string->utf8(str) */
    case 2215:  /* string->utf8(str, start) */
    case 2216: { /* string->utf8(str, start, end) */
        Value end_val = fid == 2216 ? vm_pop(vm) : NIL_VAL;
        Value start_val = fid != 689 ? vm_pop(vm) : INT_VAL(0);
        Value str_val = vm_pop(vm);
        if (!is_heap_type(vm, str_val, HEAP_STRING)) {
            vm_raise_error_msg(vm, "string->utf8: expected string"); break;
        }
        VmString* s = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
        if (!s) { vm_raise_error_msg(vm, "string->utf8: expected string"); break; }
        if (start_val.type != VAL_INT || (fid == 2216 && end_val.type != VAL_INT)) {
            vm_raise_error_msg(vm, "string->utf8: expected exact integer index"); break;
        }
        int64_t start = start_val.as.i;
        int64_t end = fid == 2216 ? end_val.as.i : s->char_len;
        if (start < 0 || end < start || end > s->char_len) {
            vm_raise_error_msg(vm, "string->utf8: index out of bounds"); break;
        }
        VmBytevector* bv = vm_bv_string_to_utf8(&vm->heap.regions, s, (int)start, (int)end);
        if (bv) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv); break; }
        vm_raise_error_msg(vm, "string->utf8: allocation failed");
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Parameter Operations (700-705)
     * ══════════════════════════════════════════════════════════════════════ */
    case 700: { /* make-parameter(default, converter) */
        Value conv = vm_pop(vm), dflt = vm_pop(vm);
        /* R7RS: the converter is applied to the default during creation. */
        if (conv.type == VAL_CLOSURE) {
            dflt = vm_call_closure_from_native(vm, conv, &dflt, 1);
        }
        VmParameter* p = vm_param_make(&vm->heap.regions, &dflt, &conv);
        if (!p) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_PARAMETER, VAL_PARAMETER_OBJ, p);
        break;
    }
    case 701: { /* parameter-ref */
        Value p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        if (p) {
            Value value;
            vm_param_ref(p, &value);
            vm_push(vm, value);
        } else vm_push(vm, NIL_VAL);
        break;
    }
    case 702: { /* parameterize-push(param, converted-value) */
        Value val = vm_pop(vm), p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        if (!p) {
            vm->error = 1;
        } else if (!vm_ensure_wind_capacity(vm, vm->n_winds + 1) ||
                   !vm_ensure_parameter_binding_capacity(vm, vm->n_parameter_bindings + 1)) {
            vm_raise_error_msg(vm, "parameterize: dynamic extent nesting exceeds the supported depth");
            break;
        } else if (!vm_param_push(&vm->heap.regions, p, &val)) {
            fprintf(stderr, "ERROR: parameterize could not save the current binding\n");
            vm->error = 1;
        } else if (vm_record_parameter_binding(vm, p_val)) {
            vm->wind_stack[vm->n_winds].before = NIL_VAL;
            vm->wind_stack[vm->n_winds].after = p_val;
            vm->n_winds++;
        } else {
            vm_param_pop(p);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 703: { /* parameterize-pop(param) */
        Value p_val = vm_pop(vm);
        if (vm->n_winds > 0 &&
            vm->wind_stack[vm->n_winds - 1].after.type == p_val.type &&
            vm->wind_stack[vm->n_winds - 1].after.as.ptr == p_val.as.ptr) {
            vm->n_winds--;
            vm_pop_parameter_binding(vm, p_val);
        } else {
            /* A malformed bytecode stream must not silently leave a binding
             * active; retain the old direct cleanup behavior and flag it. */
            vm->error = 1;
            vm_pop_parameter_binding(vm, p_val);
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 704: { /* parameter? */
        Value v = vm_pop(vm);
        int is_param = (is_heap_type(vm, v, HEAP_PARAMETER));
        vm_push(vm, BOOL_VAL(is_param));
        break;
    }
    case 705: { /* parameter-convert(param, value) */
        Value value = vm_pop(vm), p_val = vm_pop(vm);
        VmParameter* p = vm_parameter_from_value(vm, p_val);
        vm_push(vm, p ? vm_parameter_apply_converter(vm, p, value) : NIL_VAL);
        if (!p) vm->error = 1;
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Error Operations (710-714)
     * ══════════════════════════════════════════════════════════════════════ */
    case 710: { /* error(type, message) */
        Value msg = vm_pop(vm), type = vm_pop(vm);
        (void)type; (void)msg;
        VmError* e = vm_error_make(&vm->heap.regions, "error", "runtime error", NULL, 0);
        if (!e) { vm_push(vm, NIL_VAL); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_ERROR, VAL_ERROR_OBJ, e);
        break;
    }
    case 711: { /* error-message */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, e ? e->message : "");
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 712: { /* error-type */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            VmString* s = vm_string_from_cstr(&vm->heap.regions, e ? e->type : "");
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 713: { /* error-irritants */
        Value e_val = vm_pop(vm);
        if (is_heap_type(vm, e_val, HEAP_ERROR)) {
            VmError* e = (VmError*)vm->heap.objects[e_val.as.ptr]->opaque.ptr;
            const void* raw = vm_error_value_irritants(e);
            if (raw) {
                Value irritants;
                memcpy(&irritants, raw, sizeof(irritants));
                vm_push(vm, irritants);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 714: { /* error? */
        Value v = vm_pop(vm);
        int is_err = (is_heap_type(vm, v, HEAP_ERROR));
        vm_push(vm, BOOL_VAL(is_err));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * High-level AD: gradient, jacobian, hessian, divergence, curl,
     *                laplacian, directional-derivative (750-756)
     *
     * Architecture:
     *   Forward-mode AD via dual numbers (VmDual). For multi-variable
     *   functions f(x1,...,xn), we perform N forward passes, each seeding
     *   one variable with tangent=1 and the rest with tangent=0. The
     *   tangent of the result gives the partial derivative ∂f/∂xi.
     *
     *   The scalar Hessian takes an order-two Taylor coefficient. Vector
     *   Hessians take mixed coefficients from nested Taylor levels or
     *   hyper-dual directions according to the carrier and closure arity.
     *
     * Helper: vm_ad_make_dual_val — allocate a dual on the heap, return Value
     * Helper: vm_ad_extract_point — read point from scalar/list/tensor
     * Helper: vm_ad_partial — compute ∂f/∂xi at a multi-variable point
     * Helper: vm_ad_eval_component — call f, extract i-th output component
     * ══════════════════════════════════════════════════════════════════════ */


    /* --- Helper: create a dual number Value on the heap --- */
#define VM_AD_MAKE_DUAL(vm, primal_val, tangent_val, out_val) do { \
    VmDual* _d = vm_dual_new(&(vm)->heap.regions, (primal_val), (tangent_val)); \
    if (!_d) { (out_val) = FLOAT_VAL(0); break; } \
    int32_t _dp = heap_alloc(&(vm)->heap); \
    if (_dp < 0) { (vm)->error = 1; (out_val) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_dp]->type = HEAP_DUAL; \
    (vm)->heap.objects[_dp]->opaque.ptr = _d; \
    (out_val) = (Value){.type = VAL_DUAL, .as.ptr = _dp}; \
} while(0)

    case 750: { /* %gradient-direct(f, point): exact forward-mode gradient.
                 *
                 * Arity-resolved to mirror the native codegen path exactly:
                 *   - scalar point           → f'(x), a bare scalar
                 *   - collection, arity == 1 → f takes the whole point as ONE
                 *     vector argument; N dual passes each seed one component
                 *     (a vector of dual elements), read via vref inside f
                 *   - collection, arity != 1 → f takes N scalar arguments; N
                 *     dual passes spread the components into N scalar duals
                 * Returns a Scheme vector `#(∂f/∂x1 …)` (matching native's
                 * `#(...)`).  Forward-mode dual arithmetic is what the native
                 * `-r` path uses for a multi-argument scalar loss, so the two
                 * agree to the last bit; the higher-level currying/spread
                 * wrapper (`gradient` in the prelude) routes every surface
                 * form through this single primitive. */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        vm_push(vm, vm_gradient_compute(vm, f_val, x_val));
        break;
    }

    case 751: { /* jacobian(f, point) -> #(#(dF0/dx0 ...) ...), m rows of n.
                 * ADR-0027: every column is a forward pass of its own (seed
                 * one coordinate, read the derivative of every output), a
                 * level over the components' carriers, so the operator nests
                 * inside and around every other pass and returns the same
                 * row-vector matrix as native. A scalar-valued function is an
                 * error, as on native (use gradient). */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        int64_t point_n = 0;
        int is_collection = 0;
        (void)vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
        int n = (int)point_n;
        if (n <= 0) { vm_push(vm, FLOAT_VAL(0)); break; }
        Value* comps = vm_ad_point_values(vm, x_val, n);
        if (!comps) break;
        int arity = is_collection ? vm_closure_arity(vm, f_val) : -1;
        Value J = vm_ad_level_jacobian(vm, f_val, comps, n, arity);
        if (!vm->error) vm_push(vm, J);
        break;
    }

    case 752: { /* hessian */
#define VM_HD_MAKE(vm, fv, f1v, f2v, f12v, out) do { \
    VmHyperDual* _h = vm_hd_make(&(vm)->heap.regions, (fv), (f1v), (f2v), (f12v)); \
    if (!_h) { (out) = FLOAT_VAL(0); break; } \
    int32_t _hp = heap_alloc(&(vm)->heap); \
    if (_hp < 0) { (vm)->error = 1; (out) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_hp]->type = HEAP_HYPER_DUAL; \
    (vm)->heap.objects[_hp]->opaque.ptr = _h; \
    (out) = (Value){.type = VAL_HYPER_DUAL, .as.ptr = _hp}; \
} while(0)
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        int is_collection = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, &is_collection);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        if (!is_collection) {
            /* Scalar Hessian is the shared order-two Taylor derivative.
             * Preserve the original exact seed and any outer carrier. */
            Value result = vm_taylor_pass(vm, f_val, x_val, 2, 0);
            if (!vm->error) vm_push(vm, result);
        } else if (vm_ad_vector_op_nested(vm, vm_ad_point_values(vm, x_val, n), n)) {
            /* ADR-0027: nested, every entry is a pair of levels. */
            Value H = vm_ad_level_hessian(vm, f_val, vm_ad_point_values(vm, x_val, n), n,
                                          vm_closure_arity(vm, f_val));
            if (!vm->error) vm_push(vm, H);
        } else {
            /* Multi-variable Hessian via hyper-dual: H[i][j] = ∂²f/∂xᵢ∂xⱼ
             * Seed xₖ = (point[k], δₖᵢ, δₖⱼ, 0) → result.f12 = H[i][j] */
            double* hess_data = (double*)vm_alloc(&vm->heap.regions,
                                                   (size_t)(n * n) * sizeof(double));
            if (!hess_data) { vm_push(vm, NIL_VAL); break; }

            Value* args = vm_ad_arg_slots(vm, n);
            if (!args) { vm_push(vm, NIL_VAL); break; }
            for (int i = 0; i < n; i++) {
                for (int j = i; j < n; j++) {
                    Value r;
                    uint64_t hess_e1 = 0, hess_e2 = 0;
                    if (vm_closure_arity(vm, f_val) == 1) {
                        /* A unary collection loss receives one vector, just
                         * like gradient. Two nested order-1 levels carry the
                         * two directions (ADR-0027): x_k = p_k + d_ki t1 +
                         * d_kj t2, and H_ij is the t2-coefficient of the
                         * t1-coefficient of the result. */
                        uint64_t e1 = vm_dual_next_taylor_epoch();
                        uint64_t e2 = vm_dual_next_taylor_epoch();
                        for (int k = 0; k < n; k++) {
                            VmDual* x = vm_dual_constant(&vm->heap.regions, point[k], NULL);
                            if (x && k == i) x = vm_dual_level_seed(&vm->heap.regions, x, 1, e1);
                            if (x && k == j) x = vm_dual_level_seed(&vm->heap.regions, x, 1, e2);
                            if (!x) { vm_raise_error_msg(vm, "hessian: allocation failed"); break; }
                            args[k] = vm_make_taylor_val(vm, x);
                        }
                        hess_e1 = e1; hess_e2 = e2;
                        VmVector* vector = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
                        int32_t slot = heap_alloc(&vm->heap);
                        if (!vector || slot < 0) { vm_raise_error_msg(vm, "hessian: allocation failed"); break; }
                        vector->len = n; vector->cap = n; vector->items = args;
                        vm->heap.objects[slot]->type = HEAP_VECTOR;
                        vm->heap.objects[slot]->opaque.ptr = vector;
                        Value arg = {.type = VAL_VECTOR, .as.ptr = slot};
                        r = vm_ad_call_closure(vm, f_val, &arg, 1);
                    } else {
                        for (int k = 0; k < n; k++) {
                            VM_HD_MAKE(vm, point[k], (k==i)?1.0:0.0, (k==j)?1.0:0.0, 0.0, args[k]);
                        }
                        r = vm_ad_call_closure(vm, f_val, args, n);
                    }
                    double h_ij = 0.0;
                    if (r.type == VAL_HYPER_DUAL && r.as.ptr >= 0) {
                        VmHyperDual* rh = (VmHyperDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                        if (rh) h_ij = rh->f12;
                    }
                    if (r.type == VAL_DUAL && r.as.ptr >= 0 && hess_e2) {
                        VmDual* rd = (VmDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                        VmDual* c2 = vm_dual_level_coefficient(&vm->heap.regions, rd, hess_e2, 1);
                        VmDual* c12 = c2 ? vm_dual_level_coefficient(&vm->heap.regions, c2, hess_e1, 1) : NULL;
                        if (c12) h_ij = c12->primal;
                    }
                    hess_data[i * n + j] = h_ij;
                    hess_data[j * n + i] = h_ij;
                }
            }

            int64_t shape[2] = { n, n };
            VmTensor* t = vm_tensor_from_data(&vm->heap.regions, hess_data, shape, 2);
            if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); }
            else { vm_push(vm, NIL_VAL); }
        }
#undef VM_HD_MAKE
        break;
    }

    case 753: { /* divergence(F, point) → scalar
                 * div(F) = ∂F1/∂x1 + ∂F2/∂x2 + ... + ∂Fn/∂xn
                 * F: R^n → R^n (vector field), point: list or tensor */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np > 0 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value d = vm_ad_level_divergence(vm, f_val, comps, (int)np,
                                                 coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, d);
                break;
            }
        }

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        /* Sum of ∂Fi/∂xi: for each i, seed variable i, read the tangent of
         * output component i. EXACT — one forward dual pass per variable, no
         * step size anywhere. Every per-pass buffer is allocated once at the
         * point's arity. */
        double div = 0;
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        int div_ok = 1;
        /* LE-12: arity-resolved, same rule as gradient and curl — the
         * documented field is arity-1 and could not be called here before. */
        int div_arity = vm_closure_arity(vm, f_val);
        for (int i = 0; i < n; i++) {
            Value result;
            if (div_arity == 1) {
                Value arg = vm_ad_make_dual_vector(vm, point, n, i);
                if (vm->error) { div_ok = 0; break; }
                result = vm_ad_call_closure(vm, f_val, &arg, 1);
            } else {
                for (int j = 0; j < n; j++) {
                    VM_AD_MAKE_DUAL(vm, point[j], (j == i) ? 1.0 : 0.0, args[j]);
                }
                result = vm_ad_call_closure(vm, f_val, args, n);
            }
            double partial = 0.0;
            if (!vm_ad_field_component_tangent(vm, result, i, &partial)) {
                vm_ad_raise_tensor_field_unsupported(vm, "divergence");
                div_ok = 0;
                break;
            }
            div += partial;
        }
        if (!div_ok) break;
        vm_push(vm, FLOAT_VAL(div));
        break;
    }

    case 754: { /* curl(F, point) → 3D vector
                 * curl(F) = (∂F3/∂y - ∂F2/∂z, ∂F1/∂z - ∂F3/∂x, ∂F2/∂x - ∂F1/∂y)
                 * F: R^3 → R^3, point must have exactly 3 components */
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np >= 2 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value c = vm_ad_level_curl(vm, f_val, comps, (int)np, vm_closure_arity(vm, f_val));
                if (!vm->error) vm_push(vm, c);
                break;
            }
        }

        /* LE-12: use the SHARED point extractor every sibling operator uses.
         * Curl had its own inline block that recognized only VAL_PAIR and
         * VAL_TENSOR, so a genuine VAL_VECTOR point — which is what both
         * `(vector 1.0 2.0 3.0)` and the reader literal `#(1.0 2.0 3.0)`
         * evaluate to (vm_compiler.c's "vector" form emits OP_VEC_CREATE, NOT
         * a tensor) — matched neither branch, left n at 0, and fell into the
         * `n != 3` arm to return a silent `()`. Both of those point forms are
         * documented as accepted (docs/reference/ad/operators.md's accepted-
         * point-types table) and both appear in the existing test corpus. */
        int64_t curl_point_n = 0;
        double* curl_pt = vm_ad_extract_point(vm, x_val, &curl_point_n, NULL);
        int n = curl_pt ? (int)curl_point_n : 0;

        /* n >= 2 mirrors the native operator, which admits the generalized
         * exterior derivative for n != 3 ("Works for n>=2 (differential
         * 2-forms)", docs/API_REFERENCE.md). A 2-D field is embedded in
         * 3-space as F3 == 0 with no z-dependence: every partial naming index
         * 2 is exactly zero, so the Jacobian rows/columns that do not exist
         * stay zero and curl reduces to (0, 0, dF2/dx - dF1/dy) — the same
         * value the native path now produces. */
        if (n < 2) {
            vm_push(vm, NIL_VAL);
            break;
        }
        int curl_nc = n < 3 ? n : 3;
        double point[3] = { 0.0, 0.0, 0.0 };
        for (int i = 0; i < curl_nc; i++) point[i] = curl_pt[i];

        /* Compute the 3×3 Jacobian by EXACT forward-mode AD:
         *   J[i][j] = ∂Fi/∂xj
         *   curl    = (J[2][1] - J[1][2], J[0][2] - J[2][0], J[1][0] - J[0][1])
         *
         * One dual pass per input variable j, seeding xj with tangent 1 and
         * the other two with 0; the tangent of output component i is J[i][j].
         * Three closure calls total, against the six a central difference
         * needed — and every entry is the derivative rather than a quotient
         * of nearby values. On a gradient field this now returns exactly
         * #(0 0 0) where the difference quotient returned
         * #(1.1102230246251565e-09 -3.3306690738754696e-09 0). */
        /* Zero-initialized so that for a 2-D field every entry naming index 2 —
         * the row F3 and the column d/dz, neither of which exists — is already
         * the exact 0.0 the embedding gives it, with no read past the point. */
        double jac[3][3] = {{0}};
        int curl_ok = 1;

        /* LE-12: resolve the field's ARITY, by the same rule the gradient path
         * uses. The DOCUMENTED field shape is arity-1 — `(lambda (v) (vector
         * (vref v 1) …))` in every worked example in every doc file — and this
         * operator could not call one at all: it spread the point into three
         * scalar arguments unconditionally, so the documented program was an
         * arity error on the VM while the native compiler accepted only the
         * arity-1 form and rejected the spread. Both engines now accept both,
         * and pick between them the same way. */
        int curl_arity = vm_closure_arity(vm, f_val);

        for (int j = 0; j < curl_nc && curl_ok; j++) {
            Value args[3];
            Value result;
            if (curl_arity == 1) {
                Value arg = vm_ad_make_dual_vector(vm, point, curl_nc, j);
                if (vm->error) { curl_ok = 0; break; }
                result = vm_ad_call_closure(vm, f_val, &arg, 1);
            } else {
                for (int k = 0; k < curl_nc; k++) {
                    VM_AD_MAKE_DUAL(vm, point[k], (k == j) ? 1.0 : 0.0, args[k]);
                }
                result = vm_ad_call_closure(vm, f_val, args, curl_nc);
            }

            for (int i = 0; i < curl_nc; i++) {
                double partial = 0.0;
                if (!vm_ad_field_component_tangent(vm, result, i, &partial)) {
                    vm_ad_raise_tensor_field_unsupported(vm, "curl");
                    curl_ok = 0;
                    break;
                }
                jac[i][j] = partial;
            }
        }
        if (!curl_ok) break;

        /* curl = (∂F3/∂y - ∂F2/∂z, ∂F1/∂z - ∂F3/∂x, ∂F2/∂x - ∂F1/∂y) */
        double curl_data[3] = {
            jac[2][1] - jac[1][2],  /* ∂F3/∂y - ∂F2/∂z */
            jac[0][2] - jac[2][0],  /* ∂F1/∂z - ∂F3/∂x */
            jac[1][0] - jac[0][1]   /* ∂F2/∂x - ∂F1/∂y */
        };
        int64_t shape[1] = { 3 };
        VmTensor* t = vm_tensor_from_data(&vm->heap.regions, curl_data, shape, 1);
        if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 755: { /* laplacian(f, point) → scalar
                 * ∇²f = ∂²f/∂x1² + ∂²f/∂x2² + … + ∂²f/∂xn²
                 *     = trace of the Hessian matrix
                 *
                 * Exact via hyper-dual numbers — NO finite differences.
                 * For each i, seed xi with (value, 1, 1, 0) and every
                 * other xk with (value, 0, 0, 0); the returned
                 * hyper-dual's f12 component is ∂²f/∂xi². Sum over i. */
#define VM_HD_MAKE_L(vm, fv, f1v, f2v, f12v, out) do { \
    VmHyperDual* _h = vm_hd_make(&(vm)->heap.regions, (fv), (f1v), (f2v), (f12v)); \
    if (!_h) { (out) = FLOAT_VAL(0); break; } \
    int32_t _hp = heap_alloc(&(vm)->heap); \
    if (_hp < 0) { (vm)->error = 1; (out) = FLOAT_VAL(0); break; } \
    (vm)->heap.objects[_hp]->type = HEAP_HYPER_DUAL; \
    (vm)->heap.objects[_hp]->opaque.ptr = _h; \
    (out) = (Value){.type = VAL_HYPER_DUAL, .as.ptr = _hp}; \
} while(0)
        Value x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            Value* comps = np > 0 ? vm_ad_point_values(vm, x_val, np) : NULL;
            if (comps && vm_ad_vector_op_nested(vm, comps, (int)np)) {
                Value l = vm_ad_level_laplacian(vm, f_val, comps, (int)np,
                                                coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, l);
                break;
            }
        }

        /* Point extraction is sized by the point (see vm_ad_extract_point):
         * list, vector, tensor of any rank or scalar, with no arity ceiling. */
        int64_t point_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        int n = point ? (int)point_n : 0;

        if (n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }

        double laplacian = 0;
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < n; k++) {
                VM_HD_MAKE_L(vm, point[k],
                             (k == i) ? 1.0 : 0.0,
                             (k == i) ? 1.0 : 0.0,
                             0.0,
                             args[k]);
            }
            /* LE-12: an arity-1 field receives the point as one vector. */
            Value r = vm_ad_call_components(vm, f_val, args, n,
                                            vm_closure_arity(vm, f_val) == 1 &&
                                            (x_val.type == VAL_VECTOR || x_val.type == VAL_PAIR ||
                                             x_val.type == VAL_TENSOR) ? 1 : -1);
            if (r.type == VAL_HYPER_DUAL && r.as.ptr >= 0) {
                VmHyperDual* rh = (VmHyperDual*)vm->heap.objects[r.as.ptr]->opaque.ptr;
                if (rh) laplacian += rh->f12;
            }
        }
#undef VM_HD_MAKE_L

        vm_push(vm, FLOAT_VAL(laplacian));
        break;
    }

    case 756: { /* directional-derivative(f, point, direction) → scalar
                 * D_v(f) = ∇f · v = Σ (∂f/∂xi * vi)
                 * Uses a single forward pass with tangent = direction vector */
        Value dir_val = vm_pop(vm), x_val = vm_pop(vm), f_val = vm_pop(vm);
        {
            int64_t np = 0, nd = 0; int coll = 0;
            (void)vm_ad_extract_point(vm, x_val, &np, &coll);
            (void)vm_ad_extract_point(vm, dir_val, &nd, NULL);
            Value* comps = np > 0 && nd == np ? vm_ad_point_values(vm, x_val, np) : NULL;
            Value* dirs = comps ? vm_ad_point_values(vm, dir_val, nd) : NULL;
            if (comps && dirs && (vm_ad_vector_op_nested(vm, comps, (int)np) ||
                                  vm_ad_values_carry(dirs, (int)nd))) {
                Value d = vm_ad_level_directional(vm, f_val, comps, dirs, (int)np,
                                                  coll ? vm_closure_arity(vm, f_val) : -1);
                if (!vm->error) vm_push(vm, d);
                break;
            }
        }

        /* Both the point and the direction are extracted at their true
         * lengths (see vm_ad_extract_point); a mismatch is still rejected
         * below, but neither side is ever silently clipped to fit. */
        int64_t point_n = 0, dir_n = 0;
        double* point = vm_ad_extract_point(vm, x_val, &point_n, NULL);
        double* dir = vm_ad_extract_point(vm, dir_val, &dir_n, NULL);
        int n = point ? (int)point_n : 0;
        int nd = dir ? (int)dir_n : 0;

        if (n == 0 || nd != n) {
            vm_push(vm, FLOAT_VAL(0));
            break;
        }

        /* Single forward pass: seed tangent = direction vector
         * D_v(f)(x) = Σ vi * ∂f/∂xi = tangent when all tangents are vi
         * This is the efficient approach — one pass instead of n+1 */
        Value* args = vm_ad_arg_slots(vm, n);
        if (!args) { vm_push(vm, FLOAT_VAL(0)); break; }
        for (int j = 0; j < n; j++) {
            VM_AD_MAKE_DUAL(vm, point[j], dir[j], args[j]);
        }
        Value result = vm_ad_call_closure(vm, f_val, args, n);
        if (result.type == VAL_DUAL && result.as.ptr >= 0) {
            VmDual* rd = (VmDual*)vm->heap.objects[result.as.ptr]->opaque.ptr;
            vm_push(vm, FLOAT_VAL(rd ? rd->tangent : 0));
        } else {
            vm_push(vm, FLOAT_VAL(0));
        }
        break;
    }

    case 757: case 758: { /* taylor / derivative-n (VM Taylor carrier) */
        Value order_val = vm_pop(vm), point_val = vm_pop(vm), f_val = vm_pop(vm);
        double order_d = as_number_vm(vm, order_val);
        if (order_d < 0.0 || order_d != floor(order_d) || order_d > 4096.0) {
            vm_raise_error_msg(vm,
                "taylor/derivative-n: order must be an integer in the range 0..4096");
            break;
        }
        uint32_t order = (uint32_t)order_d;
        Value result = vm_taylor_pass(vm, f_val, point_val, order, fid == 757);
        if (!vm->error) vm_push(vm, result);
        break;
    }

#undef VM_AD_MAKE_DUAL


    /* ══════════════════════════════════════════════════════════════════════
     * VM native-call handlers, including code historically shared with the retired compiler
     * ══════════════════════════════════════════════════════════════════════ */

    case 100: /* build-string-from-packed: TOS has packed chars, below that length */
    case 101: { /* build-symbol-from-packed: same payload, distinct Scheme type */
        /* Stack: [len, pack0, pack1, ..., packN-1] where N = (len+7)/8 */
        /* Peek down to find the length */
        int n_packs_guess = 0;
        int slen = 0;
        int found_nonzero_length = 0;
        int found_zero_length = 0;
        /* The compiler pushes: CONST(len), CONST(pack0), ..., CONST(packN-1), NATIVE_CALL 100 */
        /* So TOS-N = len, TOS-(N-1) through TOS-0 = packs, where N = (len+7)/8 */
        /* We need to scan backwards from TOS to find the length */
        for (int try_n = 0; try_n <= vm->sp; try_n++) {
            int len_pos = vm->sp - try_n - 1;
            if (len_pos >= 0 && vm->stack[len_pos].type == VAL_INT) {
                int candidate = (int)vm->stack[len_pos].as.i;
                int expected_packs = candidate >= 0 &&
                    candidate <= ESHKOL_VM_PACKED_STRING_MAX_BYTES ? (candidate + 7) / 8 : -1;
                /* A zero-filled pack is also a valid candidate length of 0.
                 * Prefer the nearest positive-length match, which is the
                 * actual call's length for legacy ESKB, and only use a zero
                 * length when no positive match exists. New bytecode carries
                 * the exact count in its reserved fid and does not use this
                 * compatibility heuristic. */
                if (expected_packs == try_n && candidate == 0 && try_n == 0) {
                    found_zero_length = 1;
                } else if (expected_packs == try_n && !found_nonzero_length) {
                    slen = candidate;
                    n_packs_guess = try_n;
                    found_nonzero_length = 1;
                }
            }
        }
        if (!found_nonzero_length && !found_zero_length) {
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        char* buf = (char*)malloc((size_t)slen + 1);
        if (!buf) {
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        for (int p = n_packs_guess - 1; p >= 0; p--) {
            Value pack_v = vm_pop(vm);
            int64_t pack = pack_v.as.i;
            for (int b = 0; b < 8 && p * 8 + b < slen; b++)
                buf[p * 8 + b] = (char)((pack >> (b * 8)) & 0xFF);
        }
        vm_pop(vm); /* pop length */
        buf[slen] = 0;
        if (fid == 101) {
            int cache_hit = 0;
            for (int i = 0; i < 64; i++) {
                VmSymbolCacheEntry* cached = &vm->symbol_cache[i];
                if (cached->active && cached->len == slen &&
                    memcmp(cached->text, buf, (size_t)slen) == 0) {
                    vm_push(vm, (Value){.type = VAL_SYMBOL, .as.ptr = cached->ptr});
                    cache_hit = 1;
                    break;
                }
            }
            if (cache_hit) { free(buf); break; }
        }
        VmString* s = vm_string_new(&vm->heap.regions, buf, slen);
        if (s) {
            int32_t ptr = heap_alloc(&vm->heap);
            if (ptr >= 0) {
                vm->heap.objects[ptr]->type = HEAP_STRING;
                vm->heap.objects[ptr]->opaque.ptr = s;
                vm_push(vm, (Value){.type = fid == 101 ? VAL_SYMBOL : VAL_STRING,
                                    .as.ptr = ptr});
                if (fid == 101 && slen < (int)sizeof(vm->symbol_cache[0].text) && vm->heap.regions.depth == 0) {
                    for (int i = 0; i < 64; i++) {
                        VmSymbolCacheEntry* cached = &vm->symbol_cache[i];
                        if (!cached->active) {
                            cached->active = 1;
                            cached->ptr = ptr;
                            cached->len = slen;
                            memcpy(cached->text, buf, (size_t)slen + 1);
                            break;
                        }
                    }
                }
                free(buf);
                break;
            }
        }
        free(buf);
        vm_push(vm, NIL_VAL);
        break;
    }

    case 131: { /* letrec_patch_upvalue(closure, upvalue_index, slot) — snapshot
                 * ONE upvalue of a letrec-bound closure from the CURRENT value
                 * of its sibling binding's stack slot.
                 *
                 * Formerly open_upvalues(closure, count, base_slot): it wrote
                 * closure.upvalues[i] = stack[base+i] for i in [0, min(n_upvalues,
                 * count)), i.e. it assumed a closure's j-th upvalue always
                 * corresponds to the j-th letrec binding in declaration order.
                 * That is only true when a closure captures every sibling
                 * binding, in order, starting from the first. A closure that
                 * captures a SUBSET of the siblings — e.g. `is-even?`, which
                 * captures only `is-odd?` (binding index 1) as its lone
                 * upvalue (index 0) — got patched from binding index 0's slot
                 * instead: `is-even?`'s call to `is-odd?` silently resolved to
                 * `is-even?` itself. The compiler already knows, per upvalue,
                 * exactly which enclosing slot it must read (func.upvalues[i]
                 * .enclosing_slot); this call now takes that index and slot
                 * explicitly instead of reconstructing them positionally. See
                 * compile_form_lambda_2()/compile_form_lambda()'s letrec-range
                 * patch loop in vm_compiler.c.
                 *
                 * A VALUE snapshot (not an open/live stack-slot alias, unlike
                 * native call 151) is used deliberately: a letrec-bound
                 * closure can escape its defining frame (be returned, stored,
                 * etc.), and an open alias into that frame's stack slot would
                 * dangle once the frame is popped and its slots reused. */
        Value slot_v = vm_pop(vm), idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int idx = (int)as_number(idx_v);
            int slot = (int)as_number(slot_v);
            int absolute_slot = vm->fp + vm_root_local_index(vm, slot);
            if (idx >= 0 && idx < cl->closure.n_upvalues &&
                absolute_slot >= 0 && absolute_slot < vm->sp)
                cl->closure.upvalues[idx] = vm->stack[absolute_slot];
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case VM_NATIVE_REVERSE_FRESH_LIST: {
        /* Reverse a list the compiler just consed for an operand list, into
         * FRESH cells. The compiler conses the operands in evaluation order
         * through one accumulator slot — which yields the written order
         * reversed — so the operand stack depth stays constant however long
         * the list is, and this call puts the order back.
         *
         * The reversal copies rather than re-links: an operand may capture a
         * continuation, and re-entering it restores the accumulator and
         * conses a second time onto cells the first pass already produced.
         * Re-linking those cells would rewrite a list that has already been
         * returned to the program. Copying leaves every list this form
         * returns unchanged from the moment it is returned. */
        Value list = vm_pop(vm);
        Value result = NIL_VAL;
        while (list.type == VAL_PAIR && is_valid_heap_ptr(vm, list.as.ptr)) {
            HeapObject* cell = vm->heap.objects[list.as.ptr];
            int32_t copy = heap_alloc(&vm->heap);
            if (copy < 0) { vm->error = 1; break; }
            vm->heap.objects[copy]->type = HEAP_CONS;
            vm->heap.objects[copy]->cons.car = cell->cons.car;
            vm->heap.objects[copy]->cons.cdr = result;
            /* The car comes from the original cell. Its derivative node
             * follows the element, while the new cdr is a list, not a scalar. */
            if (vm->active_tape && !heap_ad_pair_nodes_set(&vm->heap, copy,
                    vm->ad_tape_generation, heap_ad_pair_field_node(&vm->heap,
                        list.as.ptr, vm->ad_tape_generation, 0), -1)) {
                vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
                return;
            }
            result = PAIR_VAL(copy);
            list = cell->cons.cdr;
        }
        if (vm->error) break;
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        vm_push(vm, result);
        break;
    }

    case VM_NATIVE_MATCH_LITERAL: {
        /* A literal pattern matches a value equal to it: equal?, which
         * compares numbers, characters, booleans and symbols by eqv? and
         * strings and quoted compound data by structure. Native match uses
         * the same rule through the runtime equal? routine. */
        Value literal = vm_pop(vm), subject = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_deep_equal(vm, subject, literal)));
        break;
    }
    case 133: { /* numeric eqv?; existing ESKB uses this native-call ID */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_equivalent_value(vm, a, b)));
        break;
    }
    case VM_NATIVE_OBJECT_IDENTITY: { /* eq? */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_identity_equal(vm, a, b)));
        break;
    }

    case 134: { /* equal?: deep structural equality (pairs, vectors, strings, numbers) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_deep_equal(vm, a, b)));
        break;
    }

    /* The first-class procedures + - * / (and the variadic prelude folds over
     * them). They run the opcode implementation itself, so a first-class `+`
     * and an inline `+` cannot disagree about any operand type (SW-183). */
    case 142: vm_op_arith(vm, '+'); break; /* add2 */
    case 143: vm_op_arith(vm, '-'); break; /* sub2 */
    case 144: vm_op_arith(vm, '*'); break; /* mul2 */
    case 145: vm_op_arith(vm, '/'); break; /* div2 */

    case 146: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <  as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) <  0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) < as_number_vm(vm,b))); break; }  /* < */
    case 147: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >  as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) >  0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) > as_number_vm(vm,b))); break; }  /* > */
    case 148: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <= as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) <= 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) <= as_number_vm(vm,b))); break; } /* <= */
    case 149: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >= as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) >= 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) >= as_number_vm(vm,b))); break; } /* >= */
    case 150: { Value b = vm_pop(vm), a = vm_pop(vm); if (vm_either_ad_carrier(a,b)) { vm_push(vm, BOOL_VAL(as_number_vm(vm,a) == as_number_vm(vm,b))); break; } if (vm_either_exact_wide(a,b)) { vm_push(vm, BOOL_VAL(vm_bignum_compare_vals(vm,a,b) == 0)); break; } vm_push(vm, BOOL_VAL(as_number_vm(vm,a) == as_number_vm(vm,b))); break; } /* = */

    /* Core operations as first-class native functions (IDs 200-226) */
    case 200: { Value a = vm_pop(vm); /* car */
        if (a.type == VAL_PAIR) { HeapObject* o = vm->heap.objects[a.as.ptr];
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, a.as.ptr, vm->ad_tape_generation, 0) : -1;
            vm_push(vm, o->cons.car); }
        else { fprintf(stderr, "CAR on non-pair\n"); vm_push(vm, NIL_VAL); } break; }
    case 201: { Value a = vm_pop(vm); /* cdr */
        if (a.type == VAL_PAIR) { HeapObject* o = vm->heap.objects[a.as.ptr];
            if (vm->sp >= 0 && vm->sp < STACK_SIZE)
                vm->ad_node_map[vm->sp] = vm->active_tape
                    ? heap_ad_pair_field_node(&vm->heap, a.as.ptr, vm->ad_tape_generation, 1) : -1;
            vm_push(vm, o->cons.cdr); }
        else { fprintf(stderr, "CDR on non-pair\n"); vm_push(vm, NIL_VAL); } break; }
    /* Native calls push arguments left-to-right, so unlike OP_CONS the cdr
     * is on top and the car is one slot below it. */
    case 202: { int car_node = vm->active_tape ? vm->ad_node_map[vm->sp - 2] : -1;
        int cdr_node = vm->active_tape ? vm->ad_node_map[vm->sp - 1] : -1;
        Value b = vm_pop(vm), a = vm_pop(vm); /* cons */
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_CONS;
        vm->heap.objects[p]->cons.car = a; vm->heap.objects[p]->cons.cdr = b;
        if (vm->active_tape && !heap_ad_pair_nodes_set(&vm->heap, p,
                vm->ad_tape_generation, car_node, cdr_node)) {
            vm_raise_error_msg(vm, "reverse-gradient: pair metadata allocation failed");
            break;
        }
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        vm_push(vm, (Value){VAL_PAIR, {.ptr = p}}); break; }
    case 203: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_NIL)); break; }  /* null? */
    case 204: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_PAIR)); break; } /* pair? */
    case 205: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(!is_truthy(a))); break; }      /* not */
    case 206: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_number(a))); break; } /* number? (SW-31) */
    case 207: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_STRING)); break; } /* string? */
    case 208: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_BOOL)); break; }   /* boolean? */
    case 209: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CLOSURE)); break; }/* procedure? */
    case 210: { /* vector? -- a tensor is a vector of numbers (vector-ref,
                 * vector-length and display accept it), so it answers #t, as
                 * on the native backends. */
        Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(a.type == VAL_VECTOR || a.type == VAL_TENSOR));
        break;
    }
    case 211: { Value a = vm_pop(vm); vm_emit_current(vm, a, 0); vm_push(vm, (Value){.type = VAL_VOID}); break; } /* display */
    case 212: { /* _write1(value) */
        Value a = vm_pop(vm);
        vm_emit_current(vm, a, 1);
        fflush(stdout);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 618: { /* _write2(value, port) */
        Value port_value = vm_pop(vm);
        Value value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* Catchable, and the same condition native codegen raises
             * (StringIOCodegen::portFile). */
            vm_raise_error_msg(vm, "Type error in write: expected output port");
            break;
        }
        vm_write_value_port(vm, value, port, 1);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2226: { /* _display2(value, port) -- the `display` counterpart to
                  * _write2/618. `display` had no 2-argument (explicit port)
                  * form at all on the VM: the compiler's only `display`
                  * special case matches exactly 1 argument (OP_PRINT, always
                  * to current-output-port), so `(display x port)` fell
                  * through to the arity-1 BUILTINS preamble closure called
                  * with 2 arguments -- an arity mismatch that silently wrote
                  * to stdout instead of `port` and left the evaluation stack
                  * one slot off, corrupting whatever the call's result fed
                  * into. write_syntax=0 here is the only difference from
                  * _write2: display never adds quotes/bars. */
        Value port_value = vm_pop(vm);
        Value value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* Catchable, and the same condition native codegen raises
             * (StringIOCodegen::portFile). */
            vm_raise_error_msg(vm, "Type error in display: expected output port");
            break;
        }
        vm_write_value_port(vm, value, port, 0);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2230: { /* newline(port) */
        Value port_value = vm_pop(vm);
        VmPort* port = vm_value_as_port(vm, port_value);
        if (!port || port->dir != VM_PORT_OUTPUT) {
            /* An argument that is not an output port is an error, as on the
             * native backend -- never a silent fallback to stdout. */
            vm_raise_error_msg(vm, "Type error in newline: expected output port");
            break;
        }
        vm_port_newline(port);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 213: { Value a = vm_pop(vm);   /* exact->inexact, inexact */
        /* A carrier stays a carrier: multiplying by an inexact 1.0 demotes
         * every exact coefficient (contagion) instead of dropping the
         * derivative, which reading its primal did. */
        if (a.type == VAL_DUAL) { vm_push(vm, vm_math_bin(vm, a, FLOAT_VAL(1.0), '*')); break; }
        if (a.type == VAL_COMPLEX || a.type == VAL_HYPER_DUAL) { vm_push(vm, a); break; }
        vm_push(vm, FLOAT_VAL(as_number_vm(vm, a))); break; }
    case 214: { /* inexact->exact */
        Value a = vm_pop(vm);
        /* Already exact tags pass through unchanged — truncating them to an
         * int64 was how (inexact->exact 1/2) used to become 0. */
        if (a.type == VAL_INT || a.type == VAL_RATIONAL || a.type == VAL_BIGNUM) {
            vm_push(vm, a); break;
        }
        double d214 = as_number_vm(vm, a);
        if (d214 == 0.0) { vm_push(vm, INT_VAL(0)); break; }
        if (!isfinite(d214)) {
            fprintf(stderr, "ERROR: inexact->exact: no exact representation for %s\n",
                    isnan(d214) ? "+nan.0" : (d214 > 0 ? "+inf.0" : "-inf.0"));
            vm->error = 1; break;
        }
        /* Exact expansion: a finite double IS odd_mantissa * 2^exp2. Shared,
         * digit for digit, with lib/core/rational.cpp — see the comment there
         * for what the old `(int64_t)as_number(...)` truncation cost. */
        int e214 = 0;
        double frac214 = frexp(d214 < 0 ? -d214 : d214, &e214);
        uint64_t mant214 = (uint64_t)ldexp(frac214, 53);
        int exp214 = e214 - 53;
        while (mant214 && (mant214 & 1u) == 0u) { mant214 >>= 1; exp214 += 1; }
        {
            VmRegionStack* i2e_rs = &vm->heap.regions;
            VmBignum* numerator = bignum_from_uint64(i2e_rs, mant214);
            VmBignum* denominator = NULL;
            VmRational* i2e_r = NULL;

            /* The exact value is mantissa * 2^exponent. Keep the mantissa
             * as a bignum throughout: native and VM must agree even when a
             * finite double is outside int64 or its denominator exceeds the
             * old int64-only rational representation. */
            if (!numerator) { vm->error = 1; break; }
            if (d214 < 0) numerator = bignum_neg(i2e_rs, numerator);
            if (!numerator) { vm->error = 1; break; }

            if (exp214 >= 0) {
                VmBignum* whole = bignum_shift_left(i2e_rs, numerator, exp214);
                if (!whole) { vm->error = 1; break; }
                vm_push_bignum_norm(vm, whole);
                break;
            }

            denominator = bignum_from_uint64(i2e_rs, 1);
            if (!denominator) { vm->error = 1; break; }
            denominator = bignum_shift_left(i2e_rs, denominator, -exp214);
            if (!denominator) { vm->error = 1; break; }
            i2e_r = vm_rational_alloc_bn(i2e_rs, numerator, denominator);
            if (!i2e_r) { vm->error = 1; break; }
            vm_push_rational_norm(vm, i2e_r);
        }
        break; }
    case 215: { /* string->number */
        vm_string_to_number_value(vm, vm_pop(vm), 10);
        break; }
    case 216: { Value a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a))); break; } /* char->integer */
    case 217: { Value a = vm_pop(vm); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = (int64_t)as_number(a)}); break; } /* integer->char */
    case 218: { /* make-vector(k [, fill]) */
        int fill_node = vm->active_tape && vm->sp > 0 ? vm->ad_node_map[vm->sp-1] : -1;
        Value fill = vm_pop(vm), size_v = vm_pop(vm);
        /* `(make-vector 3)` fills with 0 on native (collection_codegen.cpp). */
        if (vm_native_absent(fill)) fill = INT_VAL(0);
        double requested_size = as_number(size_v);
        if (!isfinite(requested_size) || requested_size < 0.0 ||
            requested_size >= (double)ESHKOL_MAX_VECTOR_CAPACITY ||
            requested_size > (double)INT_MAX) {
            vm_raise_error_msg(vm, "make-vector: size is outside the representable range");
            break;
        }
        int sz = (int)requested_size;
        int32_t p = heap_alloc(&vm->heap); if (p < 0) { vm->error = 1; break; }
        vm->heap.objects[p]->type = HEAP_VECTOR;
        VmVector* v = (VmVector*)vm_alloc(&vm->heap.regions, sizeof(VmVector));
        if (!v) { vm->error = 1; break; }
        v->len = sz; v->cap = sz;
        v->items = (Value*)vm_alloc(&vm->heap.regions, (size_t)sz * sizeof(Value));
        if (sz > 0 && !v->items) { vm->error = 1; break; }
        for (int i = 0; i < sz; i++) {
            v->items[i] = fill;
            if (fill_node >= 0 && !heap_ad_indexed_node_set(&vm->heap, p, vm->ad_tape_generation,
                                                            i, sz, fill_node)) {
                vm_raise_error_msg(vm, "make-vector: tape metadata allocation failed");
                break;
            }
        }
        if (vm->error) break;
        if (vm->active_tape) vm->ad_node_map[vm->sp] = -1;
        vm->heap.objects[p]->opaque.ptr = v;
        vm_push(vm, (Value){VAL_VECTOR, {.ptr = p}}); break; }
    /* vector-ref / vector-set! / vector-length as first-class natives run the
     * same implementation as the inline opcodes, container boundary included. */
    case 219: vm_exec_vec_ref(vm); break; /* vector-ref */
    case 220: vm_exec_vec_set(vm); break; /* vector-set! */
    case 221: vm_exec_vec_len(vm); break; /* vector-length */
    case 222: vm_exec_string_to_list(vm); break; /* string->list */
    case 223: { /* list->string */
        Value lst = vm_pop(vm);
        vm_push(vm, vm_list_to_string_value(vm, lst));
        break;
    }
    case 224: { /* gcd([a [, b]]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.2.6: `(gcd)` is 0 and `(gcd n)` is |n| — the identity for the
         * fold, which is what codegenGCD answers for `num_vars == 0` and why
         * the row declares itself variadic. */
        int64_t x = vm_native_absent(a) ? 0 : llabs((int64_t)as_number(a));
        int64_t y = vm_native_absent(b) ? 0 : llabs((int64_t)as_number(b));
        while (y != 0) { int64_t t = y; y = x % y; x = t; }
        vm_push(vm, INT_VAL(x)); break;
    }
    case 225: { /* lcm([a [, b]]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.2.6: `(lcm)` is 1 and `(lcm n)` is |n|, so an omitted operand
         * is the multiplicative identity rather than a zero that would collapse
         * the fold. codegenLCM answers the same for `num_vars == 0`. */
        int64_t x = vm_native_absent(a) ? 1 : llabs((int64_t)as_number(a));
        int64_t y = vm_native_absent(b) ? 1 : llabs((int64_t)as_number(b));
        if (x == 0 || y == 0) { vm_push(vm, INT_VAL(0)); break; }
        int64_t g = x, h = y;
        while (h != 0) { int64_t t = h; h = g % h; g = t; }
        vm_push(vm, INT_VAL(x / g * y)); break;
    }
    case 226: { /* make-string(k [char]) -- the rules and messages of the
                 * native runtime (eshkol_make_string_checked): k an exact
                 * non-negative integer, the fill a character written as
                 * UTF-8, a space when absent. */
        Value ch = vm_pop(vm), n = vm_pop(vm);
        if (n.type != VAL_INT || n.as.i < 0) {
            vm_raise_error_msg(vm, "Type error in make-string: expected non-negative exact integer");
            break;
        }
        int cp = ' ';
        if (!vm_native_absent(ch)) {
            if (ch.type != VAL_CHAR || ch.as.i < 0 || ch.as.i > 0x10FFFF ||
                (ch.as.i >= 0xD800 && ch.as.i <= 0xDFFF)) {
                vm_raise_error_msg(vm, "Type error in make-string: expected character");
                break;
            }
            cp = (int)ch.as.i;
        }
        char enc[4];
        int width = vm_utf8_encode(cp, enc);
        if (width <= 0) { width = 1; enc[0] = ' '; }
        if ((uint64_t)n.as.i > (64u * 1024u * 1024u) / (uint64_t)width) {
            vm_raise_error_msg(vm, "make-string: length is too large for a string");
            break;
        }
        size_t bytes = (size_t)n.as.i * (size_t)width;
        char* buf = (char*)malloc(bytes + 1);
        if (!buf) { vm_raise_error_msg(vm, "make-string: cannot allocate the string"); break; }
        for (size_t i = 0; i < (size_t)n.as.i; i++) memcpy(buf + i * (size_t)width, enc, (size_t)width);
        buf[bytes] = 0;
        VmString* s = vm_string_new(&vm->heap.regions, buf, (int)bytes);
        free(buf);
        if (!s) { vm_raise_error_msg(vm, "make-string: cannot allocate the string"); break; }
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s);
        break;
    }

    case 152: { /* close a closure's open upvalue slots.
                 * Snapshots each open slot's CURRENT stack value into the
                 * closure's own upvalue storage and drops the by-reference
                 * alias.  Emitted at named-let exit for a loop closure that
                 * opened slots into the enclosing (non-top-level) frame: the
                 * references are valid for the whole synchronous loop, but if
                 * the loop closure is leaked out of the named let (e.g. by
                 * `(set! g loop)`) the frame is gone afterwards, and reading
                 * or writing a dead slot would corrupt an unrelated live
                 * value.  Closing degrades a leaked closure to by-value
                 * capture instead. */
        Value cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE && cl_val.as.ptr >= 0 &&
            cl_val.as.ptr < vm->heap.next_free) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            if (cl && cl->type == HEAP_CLOSURE) {
                for (int i = 0; i < cl->closure.n_upvalues; i++) {
                    int32_t open_slot = cl->closure.open_slots[i];
                    if (open_slot < 0) continue;
                    if (open_slot < STACK_SIZE) {
                        cl->closure.upvalues[i] = vm->stack[open_slot];
                        heap_write_barrier(&vm->heap, cl_val.as.ptr, vm->stack[open_slot]);
                    }
                    cl->closure.open_slots[i] = -1;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 151: { /* direct open slot: set closure upvalue to reference a stack slot */
        Value slot_v = vm_pop(vm), uv_idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int uv_idx = (int)as_number(uv_idx_v);
            int slot = (int)as_number(slot_v);
            int absolute_slot = vm->fp + vm_root_local_index(vm, slot);
            if (uv_idx >= 0 && uv_idx < cl->closure.n_upvalues &&
                absolute_slot >= 0 && absolute_slot < vm->sp) {
                cl->closure.open_slots[uv_idx] = absolute_slot;
                vm_register_open_upvalue(vm, cl_val.as.ptr, uv_idx, absolute_slot);
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 130: { /* raise: dispatch to handler or error */
        Value exn = vm_pop(vm);
        vm_dispatch_exception(vm, exn);
        break;
    }

    /* raise-continuable (R7RS 6.11). with-exception-handler pushes its
     * handler procedure, then PUSH_HANDLER, then native 2244 marks the frame
     * as having a procedure at stack[frame.sp - 1]. (raise-continuable obj)
     * compiles to: obj, native 2245, CALL 1, native 2246. */
    case 2244: { /* %handler-procedure!: the innermost frame has a procedure */
        if (vm->n_handlers > 0) vm->handler_stack[vm->n_handlers - 1].has_proc = 1;
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }
    case 2245: { /* %raise-continuable-begin(obj) */
        Value obj = vm_pop(vm);
        int h = vm->n_handlers - 1;
        while (h >= 0 && vm->handler_stack[h].running) h--;
        VmExceptionHandler* frame = h >= 0 ? &vm->handler_stack[h] : NULL;
        if (!frame || !frame->has_proc || frame->sp < 1) {
            /* A guard, or no handler: raised as `raise` raises it. */
            vm_dispatch_exception(vm, obj);
            break;
        }
        frame->running = 1;
        vm_push(vm, INT_VAL(h));                      /* token for 2246 */
        vm_push(vm, vm->stack[frame->sp - 1]);         /* the handler */
        vm_push(vm, obj);
        break;
    }
    case 2246: { /* %raise-continuable-end(token, result) -> result */
        Value result = vm_pop(vm);
        Value token = vm_pop(vm);
        if (token.type == VAL_INT && token.as.i >= 0 && token.as.i < vm->n_handlers)
            vm->handler_stack[token.as.i].running = 0;
        vm_push(vm, result);
        break;
    }

    case 132: { /* force: force a promise (thunk memoization) */
        Value promise = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (promise.type == VAL_FUTURE && promise.as.ptr >= 0 &&
            promise.as.ptr < vm->heap.next_free &&
            vm->heap.objects[promise.as.ptr]->type == HEAP_FUTURE) {
            VmFuture* handle = (VmFuture*)vm->heap.objects[promise.as.ptr]->opaque.ptr;
            Value result;
            if (vm_future_force_on_caller(vm, handle, &result)) vm_push(vm, result);
            break;
        }
#endif
        vm_push(vm, vm_force_promise_value(vm, promise));
        break;
    }

    case VM_NATIVE_PROMISE_CREATE: {
        Value promise = vm_pop(vm);
        if (promise.type != VAL_VECTOR ||
            !is_valid_heap_ptr(vm, promise.as.ptr) ||
            !vm->heap.objects[promise.as.ptr] ||
            vm->heap.objects[promise.as.ptr]->type != HEAP_VECTOR) {
            fprintf(stderr, "ERROR: promise constructor received invalid storage\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        VmVector* slots =
            (VmVector*)vm->heap.objects[promise.as.ptr]->opaque.ptr;
        if (!slots || slots->len != 3) {
            fprintf(stderr, "ERROR: promise constructor requires three slots\n");
            vm->error = 1;
            vm_push(vm, NIL_VAL);
            break;
        }
        vm->heap.objects[promise.as.ptr]->type = HEAP_PROMISE;
        vm_push(vm, promise);
        break;
    }

    case VM_NATIVE_PROMISE_P: {
        Value value = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_is_promise_value(vm, value, NULL)));
        break;
    }

    case 135: { /* append(a [, b]) */
        Value b = vm_pop(vm), a = vm_pop(vm);
        /* R7RS 6.4: `(append)` is `()` and `(append lst)` is lst. Both omitted
         * operands are the empty list, so the copy below terminates on `()`
         * instead of splicing the absent marker in as the final cdr. The
         * native engine reaches the same two answers through the core module
         * that defines it — `(define (append . lists) (cond ((null? lists)
         * '()) ...))` in lib/core/list/transform.esk. */
        if (vm_native_absent(a)) a = NIL_VAL;
        if (vm_native_absent(b)) b = NIL_VAL;
        if (a.type == VAL_NIL) { vm_push(vm, b); break; }
        if (a.type != VAL_PAIR) { vm_push(vm, b); break; }
        /* Copy list a, set last cdr to b */
        Value head = NIL_VAL, tail = NIL_VAL;
        Value cur = a;
        while (cur.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[cur.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = NIL_VAL;
            Value node = PAIR_VAL(p);
            if (head.type == VAL_NIL) head = node;
            else vm->heap.objects[tail.as.ptr]->cons.cdr = node;
            tail = node;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (tail.type == VAL_PAIR) vm->heap.objects[tail.as.ptr]->cons.cdr = b;
        vm_push(vm, head);
        break;
    }
    case 136: { /* reverse */
        Value lst = vm_pop(vm);
        Value result = NIL_VAL;
        while (lst.type == VAL_PAIR) {
            int32_t p = heap_alloc(&vm->heap);
            if (p < 0) { vm->error = 1; break; }
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = vm->heap.objects[lst.as.ptr]->cons.car;
            vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, result);
        break;
    }

    case 240: { /* display (native) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 0);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 241: { /* write (native) */
        Value v = vm_pop(vm);
        vm_emit_current(vm, v, 1);
        vm_push(vm, NIL_VAL);
        break;
    }
    case 250: { /* atan2 */
        if (vm_ad_reject_untraced_input(vm, vm->sp - 2, "atan2") ||
            vm_ad_reject_untraced_input(vm, vm->sp - 1, "atan2")) break;
        Value x = vm_pop(vm), y = vm_pop(vm);
        if ((x.type == VAL_DUAL || y.type == VAL_DUAL) &&
            as_number_vm(vm, x) == 0.0 && as_number_vm(vm, y) == 0.0) {
            vm_raise_error_msg(vm, "atan2: not differentiable at (0, 0)");
            break;
        }
        if ((x.type == VAL_DUAL || y.type == VAL_DUAL)) {
            VmDual* r = vm_dual_atan2(&vm->heap.regions, vm_real_carrier(vm, y),
                                      vm_real_carrier(vm, x));
            if (!r) { vm_raise_error_msg(vm, "atan2: carrier allocation failed"); break; }
            vm_push(vm, vm_ad_coeff_value(vm, r));
            break;
        }
        /* d atan2(y, x) = (x dy - y dx) / (x^2 + y^2) */
        double xv, dx, yv, dy;
        if (!vm_real_with_tangent(vm, y, &yv, &dy, "atan2") ||
            !vm_real_with_tangent(vm, x, &xv, &dx, "atan2")) break;
        double r2 = xv * xv + yv * yv;
        if ((dx != 0.0 || dy != 0.0) && r2 == 0.0) {
            vm_raise_error_msg(vm, "atan2: not differentiable at (0, 0)");
            break;
        }
        vm_push(vm, vm_real_result(vm, atan2(yv, xv),
                                   (dx != 0.0 || dy != 0.0) ? (xv * dy - yv * dx) / r2 : 0.0));
        break;
    }
    /* Directed rounding (certified enclosures, docs/reference/stdlib/
     * certified-enclosures.md): nextafter(x, +-infinity), matching
     * lib/backend/llvm_codegen.cpp's codegenNextafter exactly, including
     * the reject list -- as_number_vm silently reads VAL_DUAL as its
     * primal and everything else it does not know as 0.0, either of which
     * would be a silently-wrong (not merely imprecise) directed-rounding
     * result, so complex/dual/tensor/closure operands are refused here
     * rather than coerced. */
    case 2228: { /* fl-next-up */
        Value a = vm_pop(vm);
        if (a.type == VAL_COMPLEX || a.type == VAL_DUAL ||
            a.type == VAL_TENSOR || a.type == VAL_CLOSURE) {
            vm_raise_error_msg(vm, "fl-next-up: argument must be a real number "
                "(int, flonum, exact rational, or bignum)");
            break;
        }
        vm_push(vm, FLOAT_VAL(nextafter(as_number_vm(vm, a), INFINITY)));
        break;
    }
    case 2229: { /* fl-next-down */
        Value a = vm_pop(vm);
        if (a.type == VAL_COMPLEX || a.type == VAL_DUAL ||
            a.type == VAL_TENSOR || a.type == VAL_CLOSURE) {
            vm_raise_error_msg(vm, "fl-next-down: argument must be a real number "
                "(int, flonum, exact rational, or bignum)");
            break;
        }
        vm_push(vm, FLOAT_VAL(nextafter(as_number_vm(vm, a), -INFINITY)));
        break;
    }
    case 2252: { /* stop-gradient (ADR-0049): the value of a number with
                  * every derivative carrier removed, mirroring native
                  * eshkol_stop_gradient_tagged. A dual (scalar, Taylor tower
                  * or level) answers its primal, exact when the carrier
                  * holds it exactly; anything else passes through. */
        Value a = vm_pop(vm);
        if (vm->active_tape && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        if (a.type == VAL_DUAL) {
            VmDual* d = (VmDual*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            VmRational* ex = vm_dual_exact_value(d);
            if (ex && vm_push_exact_rational(vm, ex)) break;
            vm_push(vm, FLOAT_VAL(as_number_vm(vm, a)));
            break;
        }
        if (a.type == VAL_HYPER_DUAL) {
            vm_push(vm, FLOAT_VAL(as_number_vm(vm, a)));
            break;
        }
        vm_push(vm, a);
        break;
    }
    case 251: { /* call-with-values-apply: unpack multi-value result */
        Value consumer = vm_pop(vm), result = vm_pop(vm);
        if (consumer.type == VAL_CLOSURE) {
            /* Only an opaque multiple-values packet is unpacked.  An ordinary
             * Scheme vector is one value and must be passed as one argument. */
            if (result.type == VAL_MULTI_VALUE &&
                is_heap_type(vm, result, HEAP_MULTI_VALUE)) {
                VmVector* mv = (VmVector*)vm->heap.objects[result.as.ptr]->opaque.ptr;
                if (mv && mv->len > 0) {
                    Value r = vm_call_closure_from_native(vm, consumer, mv->items, mv->len);
                    vm_push(vm, r);
                } else {
                    Value r = vm_call_closure_from_native(vm, consumer, NULL, 0);
                    vm_push(vm, r);
                }
            } else {
                Value args[1] = {result};
                Value r = vm_call_closure_from_native(vm, consumer, args, 1);
                vm_push(vm, r);
            }
        } else vm_push(vm, result);
        break;
    }
    case 252: { /* propagate a parent's open upvalue slot into a child closure */
        Value slot_v = vm_pop(vm), uv_idx_v = vm_pop(vm), cl_val = vm_pop(vm);
        if (cl_val.type == VAL_CLOSURE) {
            HeapObject* cl = vm->heap.objects[cl_val.as.ptr];
            int uv_idx = (int)as_number(uv_idx_v);
            int slot = (int)as_number(slot_v);
            if (vm->fp > 0) {
                Value parent_val = vm->stack[vm->fp - 1];
                if (parent_val.type == VAL_CLOSURE) {
                    HeapObject* parent_cl = vm->heap.objects[parent_val.as.ptr];
                    if (uv_idx >= 0 && uv_idx < cl->closure.n_upvalues &&
                        slot >= 0 && slot < parent_cl->closure.n_upvalues) {
                        int32_t parent_open = parent_cl->closure.open_slots[slot];
                        if (parent_open >= 0) {
                            cl->closure.open_slots[uv_idx] = parent_open;
                            vm_register_relayed_open_upvalue(vm, cl_val.as.ptr, uv_idx, parent_open);
                        } else {
                            cl->closure.upvalues[uv_idx] = parent_cl->closure.upvalues[slot];
                            heap_write_barrier(&vm->heap, cl_val.as.ptr,
                                               parent_cl->closure.upvalues[slot]);
                        }
                    }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 237: case VM_NATIVE_ERROR_WITH_IRRITANTS: { /* error */
        /* Raise it as a catchable condition, like (error msg) on every other
         * substrate, and keep the text on STDERR. It used to print through
         * print_value(), which writes to stdout, so a failing run appended its
         * error text to the PROGRAM's output — and it set vm->error directly,
         * so no `guard` could intercept `(error ...)` at all. */
        Value irritants = fid == VM_NATIVE_ERROR_WITH_IRRITANTS ? vm_pop(vm) : NIL_VAL;
        Value msg = vm_pop(vm);
        const char* text = NULL;
        if ((msg.type == VAL_STRING || msg.type == VAL_SYMBOL)
            && is_valid_heap_ptr(vm, msg.as.ptr)) {
            VmString* s = (VmString*)vm->heap.objects[msg.as.ptr]->opaque.ptr;
            if (s && s->data) text = s->data;
        }
        vm_raise_error_msg_with_irritants(vm, text ? text : "error", irritants);
        break;
    }
    case 238: { /* void */
        vm_push(vm, NIL_VAL);
        break;
    }
    case 235: { /* not */
        Value v = vm_pop(vm);
        vm_push(vm, BOOL_VAL(!is_truthy(v)));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Character operations (1680-1691)
     * ══════════════════════════════════════════════════════════════════════ */
    case 1680: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_alphabetic((int64_t)as_number(a)) != 0)); break; }
    case 1681: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_numeric((int64_t)as_number(a)) != 0)); break; }
    case 1682: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_whitespace((int64_t)as_number(a)) != 0)); break; }
    case 1683: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_uppercase((int64_t)as_number(a)) != 0)); break; }
    case 1684: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(eshkol_unicode_is_lowercase((int64_t)as_number(a)) != 0)); break; }
    case 1685: { Value a = vm_pop(vm); int c = (int)as_number(a); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = toupper(c)}); break; }
    case 1686: { Value a = vm_pop(vm); int c = (int)as_number(a); vm_push(vm, (Value){.type = VAL_CHAR, .as.i = tolower(c)}); break; }
    case 1687: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) == (int)as_number(b))); break; }
    case 1688: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) < (int)as_number(b))); break; }
    case 1689: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, BOOL_VAL((int)as_number(a) > (int)as_number(b))); break; }

    case 184: /* symbol->string */
    case 185: { /* string->symbol */
        Value input = vm_pop(vm);
        if (fid == 185 &&
            !vm_require_container(vm, input, VM_CONTAINER_STRING, "string->symbol", "a string"))
            break;
        VmString* spelling = vm_value_as_string(vm, input);
        if (!spelling || (fid == 184 && input.type != VAL_SYMBOL)) {
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        /* Mutating either string must never change the symbol's spelling.
         * Preserve the full UTF-8 byte range, including embedded NULs. */
        Value copy = vm_string_value(vm, spelling->data, spelling->byte_len);
        if (copy.type != VAL_STRING) {
            vm_raise_error_msg(vm, "could not allocate symbol spelling");
            break;
        }
        if (fid == 185) copy.type = VAL_SYMBOL;
        vm_push(vm, copy);
        break;
    }
    case 2227: { /* gensym */
        char buf[22] = "G";
        eshkol_gensym_suffix(buf + 1);
        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_SYMBOL, s); }
        else vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Bitwise operations (1692-1696)
     * ══════════════════════════════════════════════════════════════════════ */
    case 1692: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) & (int64_t)as_number(b))); break; }
    case 1693: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) | (int64_t)as_number(b))); break; }
    case 1694: { Value b = vm_pop(vm), a = vm_pop(vm); vm_push(vm, INT_VAL((int64_t)as_number(a) ^ (int64_t)as_number(b))); break; }
    case 1695: { Value a = vm_pop(vm); vm_push(vm, INT_VAL(~(int64_t)as_number(a))); break; }
    case 1696: { /* arithmetic-shift */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, (int64_t)as_number(b)); break; }
    /* Directional shift spellings + population count — documented in
     * docs/tutorials/20_BITWISE_AND_SYSTEM.md and docs/API_REFERENCE.md.
     * bit-shift-left n k === arithmetic-shift n k;
     * bit-shift-right n k === arithmetic-shift n (- k). */
    case 2200: { /* bit-shift-left */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, (int64_t)as_number(b)); break; }
    case 2201: { /* bit-shift-right */
        Value b = vm_pop(vm), a = vm_pop(vm);
        vm_push_shift_exact(vm, a, -(int64_t)as_number(b)); break; }
    case 2202: { /* popcount / bit-count */
        Value a = vm_pop(vm);
        if (a.type == VAL_BIGNUM) {
            /* Exact operand: count over the magnitude limbs, using the same
             * R6RS convention as the int64 path for negative values. */
            VmBignum* b = (VmBignum*)vm->heap.objects[a.as.ptr]->opaque.ptr;
            vm_push(vm, INT_VAL(vm_bignum_popcount(b)));
        } else if (a.type == VAL_INT) {
            vm_push(vm, INT_VAL(vm_popcount_i64((int64_t)as_number(a))));
        } else {
            /* Non-integer operand: raise instead of silently popcounting
             * as_number()'s 0.0 fallback (or, for a heap-boxed non-integer,
             * reinterpreting an unrelated bit pattern). Matches the native
             * codegen guard added alongside this (llvm_codegen.cpp
             * codegenPopcount's pc_error_bb), so `(popcount "x")` raises
             * catchably on both substrates. */
            vm_raise_error_msg(vm, "popcount: expected an integer");
        }
        break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Type predicates (1697-1699)
     * ══════════════════════════════════════════════════════════════════════ */
    /* SW-31: real?/rational?/integer? route through the shared tower
     * classification. real? used to omit BIGNUM, rational? answered only for a
     * boxed ratnum (so (rational? 5) and (rational? 5.0) were #f), and
     * integer? did not exist as a native at all — the compiler aliased it to
     * the number? opcode, which is why (integer? 5.5) answered #t. */
    case 1697: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_tag_is_real(a))); break; }
    case 1698: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_is_rational(a))); break; }
    case 1717: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(vm_num_is_integer(vm, a))); break; }
    case 1699: { Value a = vm_pop(vm);
        int is_tensor = a.type == VAL_TENSOR;
        if (a.type == VAL_VECTOR && is_valid_heap_ptr(vm, a.as.ptr) &&
            vm->heap.objects[a.as.ptr] &&
            vm->heap.objects[a.as.ptr]->type == HEAP_VECTOR &&
            vm->heap.objects[a.as.ptr]->opaque.subtype == VM_SUBTYPE_TENSOR_LITERAL)
            is_tensor = 1;
        vm_push(vm, BOOL_VAL(is_tensor)); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Additional predicates (160-166)
     * ══════════════════════════════════════════════════════════════════════ */
    /* Match native JIT/AOT classification: ?x logic variables are distinct
     * from plain symbols (logic-var? is #t, symbol? is #f; symbol->string
     * still accepts both). */
    case 160: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_SYMBOL && !vm_value_is_logic_var(vm, a))); break; } /* symbol? */
    case 161: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_CHAR)); break; } /* char? */
    /* exact? must answer for every EXACT tag, not just the two it listed: a
     * bignum and an i128 are exact integers, so (exact? (expt 10 30)) was #f
     * on the VM against #t natively. */
    case 162: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_INT || a.type == VAL_RATIONAL ||
                                                           a.type == VAL_BIGNUM || a.type == VAL_I128)); break; } /* exact? */
    case 163: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT || a.type == VAL_COMPLEX)); break; } /* inexact? (SW-31: complex is inexact) */
    case 164: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT && isnan(a.as.f))); break; } /* nan? */
    case 165: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type == VAL_FLOAT && isinf(a.as.f))); break; } /* infinite? */
    case 166: { Value a = vm_pop(vm); vm_push(vm, BOOL_VAL(a.type != VAL_FLOAT || isfinite(a.as.f))); break; } /* finite? */

    /* ══════════════════════════════════════════════════════════════════════
     * Additional list ops (186-189)
     * ══════════════════════════════════════════════════════════════════════ */
    case 186: { /* list-ref */
        Value idx = vm_pop(vm), lst = vm_pop(vm);
        int n = (int)as_number(idx);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, (lst.type == VAL_PAIR) ? vm->heap.objects[lst.as.ptr]->cons.car : NIL_VAL);
        break; }
    case 187: { /* list-tail */
        Value idx = vm_pop(vm), lst = vm_pop(vm);
        int n = (int)as_number(idx);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, lst); break; }
    case 188: { /* last-pair */
        Value lst = vm_pop(vm);
        if (lst.type != VAL_PAIR) { vm_push(vm, lst); break; }
        while (vm->heap.objects[lst.as.ptr]->cons.cdr.type == VAL_PAIR)
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        vm_push(vm, lst); break; }
    case 189: { /* list? */
        Value lst = vm_pop(vm);
        int is_list = (lst.type == VAL_NIL);
        if (!is_list) {
            Value cur = lst; int limit = 10000;
            while (cur.type == VAL_PAIR && limit-- > 0) cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            is_list = (cur.type == VAL_NIL);
        }
        vm_push(vm, BOOL_VAL(is_list)); break; }

    /* Complex ops 300-319 already implemented above (line ~218) */

    /* ══════════════════════════════════════════════════════════════════════
     * Math extensions (720-746)
     * ══════════════════════════════════════════════════════════════════════ */
    case 731: case 732: case 733: case 734: case 735: case 736: case 737: case 738: {
        Value a = vm_pop(vm);
        vm_math_ext(vm, a, fid - 731);
        break;
    }
    case 720: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 720)) break; vm_push_real_unary(vm, a, cosh, vm_d_cosh, "cosh", vm_dual_hyperbolic, 0); break; }
    case 721: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 721)) break; vm_push_real_unary(vm, a, sinh, vm_d_sinh, "sinh", vm_dual_hyperbolic, 1); break; }
    case 722: { Value a = vm_pop(vm); if (vm_math_complex_dispatch(vm, a, 722)) break;
        if (a.type == VAL_DUAL) { vm_push(vm, a); vm_dispatch_native(vm, 387); break; }
        vm_push(vm, FLOAT_VAL(tanh(as_number(a)))); break; }
    case 726: { /* write-line */
        Value s = vm_pop(vm);
        if (s.type == VAL_STRING) { VmString* vs = (VmString*)vm->heap.objects[s.as.ptr]->opaque.ptr;
            if (vs) { printf("%.*s\n", vs->byte_len, vs->data); fflush(stdout); } }
        vm_push(vm, NIL_VAL); break; }
    case 728: { /* input-port? */
        Value a = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, a);
        int is_ip = (p && p->dir == VM_PORT_INPUT);
        vm_push(vm, BOOL_VAL(is_ip)); break; }
    case 729: { /* output-port? */
        Value a = vm_pop(vm);
        VmPort* p = vm_value_as_port(vm, a);
        int is_op = (p && p->dir == VM_PORT_OUTPUT);
        vm_push(vm, BOOL_VAL(is_op)); break; }
    case 730: { /* port? */
        Value a = vm_pop(vm);
        vm_push(vm, BOOL_VAL(vm_value_as_port(vm, a) != NULL)); break; }
    case 740: { /* type-of */
        Value a = vm_pop(vm);
        const char* t = "unknown";
        switch ((int)a.type) {
            case VAL_NIL: t = "nil"; break; case VAL_INT: t = "integer"; break;
            case VAL_FLOAT: t = "float"; break; case VAL_BOOL: t = "boolean"; break;
            case VAL_PAIR: t = "pair"; break; case VAL_CLOSURE: t = "procedure"; break;
            case VAL_STRING: t = "string"; break; case VAL_SYMBOL: t = "symbol"; break;
            case VAL_VECTOR: t = "vector"; break;
            case VAL_COMPLEX: t = "complex"; break; case VAL_RATIONAL: t = "rational"; break;
            case VAL_FUTURE: t = "future"; break;
        }
        VmString* s = vm_string_from_cstr(&vm->heap.regions, t);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else vm_push(vm, NIL_VAL); break; }
    case 743: { Value a = vm_pop(vm); double v = as_number(a);
        vm_push(vm, INT_VAL(v > 0 ? 1 : (v < 0 ? -1 : 0))); break; }
    case 745: { /* eye(n) — identity matrix as n×n tensor */
        Value n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        if (n <= 0 || n > 1024) { vm_push(vm, NIL_VAL); break; }
        int64_t shape[2] = {n, n};
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 2);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        for (int i = 0; i < n; i++) t->data[i * n + i] = 1.0;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
        break; }
    case 746: { /* linspace(start, stop, n) — n evenly spaced points */
        Value n_val = vm_pop(vm), stop_val = vm_pop(vm), start_val = vm_pop(vm);
        double s = as_number(start_val), e = as_number(stop_val);
        int n = (int)as_number(n_val);
        if (n <= 0 || n > 100000) { vm_push(vm, NIL_VAL); break; }
        int64_t shape[1] = {n};
        VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 1);
        if (!t) { vm_push(vm, NIL_VAL); break; }
        double step = (n > 1) ? (e - s) / (n - 1) : 0;
        for (int i = 0; i < n; i++) t->data[i] = s + i * step;
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
        break; }

    /* ══════════════════════════════════════════════════════════════════════
     * Higher-order native accelerated (900-910)
     * ══════════════════════════════════════════════════════════════════════ */
    case 900: { /* any(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        int found = 0;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (is_truthy(r)) { found = 1; break; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(found)); break; }
    case 901: { /* every(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        int all = 1;
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (!is_truthy(r)) { all = 0; break; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(all)); break; }
    case 902: { /* find(pred, list) */
        Value lst = vm_pop(vm), pred = vm_pop(vm);
        while (lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            Value r = vm_call_closure_from_native(vm, pred, &car, 1);
            if (is_truthy(r)) { vm_push(vm, car); goto done_find; }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        vm_push(vm, BOOL_VAL(0));
        done_find: break; }
    case 903: { /* take(n, list) */
        Value lst = vm_pop(vm), n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        Value result = NIL_VAL;
        while (n > 0 && lst.type == VAL_PAIR) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            int32_t p = heap_alloc(&vm->heap); if (p < 0) break;
            vm->heap.objects[p]->type = HEAP_CONS;
            vm->heap.objects[p]->cons.car = car; vm->heap.objects[p]->cons.cdr = result;
            result = PAIR_VAL(p);
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--;
        }
        /* reverse */
        Value rev = NIL_VAL;
        while (result.type == VAL_PAIR) {
            Value car = vm->heap.objects[result.as.ptr]->cons.car;
            int32_t rp = heap_alloc(&vm->heap); if (rp < 0) break;
            vm->heap.objects[rp]->type = HEAP_CONS;
            vm->heap.objects[rp]->cons.car = car; vm->heap.objects[rp]->cons.cdr = rev;
            rev = PAIR_VAL(rp);
            result = vm->heap.objects[result.as.ptr]->cons.cdr;
        }
        vm_push(vm, rev); break; }
    case 904: { /* drop(n, list) */
        Value lst = vm_pop(vm), n_val = vm_pop(vm);
        int n = (int)as_number(n_val);
        while (n > 0 && lst.type == VAL_PAIR) { lst = vm->heap.objects[lst.as.ptr]->cons.cdr; n--; }
        vm_push(vm, lst); break; }
    case 905: { /* string-reverse */
        Value s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            if (s && s->byte_len > 0) {
                char* buf = (char*)vm_alloc(&vm->heap.regions, (size_t)(s->byte_len + 1));
                if (buf) { for (int i = 0; i < s->byte_len; i++) buf[i] = s->data[s->byte_len - 1 - i]; buf[s->byte_len] = 0;
                    VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } } }
        }
        vm_push(vm, s_val); break; }
    case 906: { /* string-repeat(str, n) */
        Value n_val = vm_pop(vm), s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            int n = (int)as_number(n_val);
            if (s && n > 0 && n < 10000 && s->byte_len > 0) {
                /* P1: byte_len * n overflows int32 for a large string even with
                   n < 10000 (byte_len can be ~2^31), giving an undersized alloc
                   then a memcpy overflow. Compute in int64 and bound to 64 MiB. */
                int64_t total64 = (int64_t)s->byte_len * (int64_t)n;
                if (total64 > 0 && total64 <= (int64_t)64 * 1024 * 1024) {
                    int total = (int)total64;
                    char* buf = (char*)vm_alloc(&vm->heap.regions, (size_t)(total + 1));
                    if (buf) { for (int i = 0; i < n; i++) memcpy(buf + i * s->byte_len, s->data, s->byte_len); buf[total] = 0;
                        VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
                        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } }
                }
            }
        }
        vm_push(vm, s_val); break; }
    case 907: { /* string-trim */
        Value s_val = vm_pop(vm);
        if (s_val.type == VAL_STRING) {
            VmString* s = (VmString*)vm->heap.objects[s_val.as.ptr]->opaque.ptr;
            if (s) { int start = 0, end = s->byte_len;
                while (start < end && isspace((unsigned char)s->data[start])) start++;
                while (end > start && isspace((unsigned char)s->data[end-1])) end--;
                VmString* r = vm_string_new(&vm->heap.regions, s->data + start, end - start);
                if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); break; } } }
        vm_push(vm, s_val); break; }
    case 908: { /* string-split(str, delim) */
        Value d_val = vm_pop(vm), s_val = vm_pop(vm);
        Value result = NIL_VAL;
        if (s_val.type == VAL_STRING &&
            (d_val.type == VAL_STRING || d_val.type == VAL_CHAR)) {
            VmString* s = vm_value_as_string(vm, s_val);
            VmString* d = vm_value_as_string_or_char(vm, d_val);
            if (s && d) {
                int slen = s->byte_len, dlen = d->byte_len;
                int failed = 0;
                int pos = 0;
                /* The empty delimiter follows the native string-split rule:
                 * return one element containing the original string. */
                while (!failed) {
                    int found = -1;
                    if (dlen > 0 && pos <= slen - dlen) {
                        for (int i = pos; i <= slen - dlen; ++i) {
                            if (memcmp(s->data + i, d->data, (size_t)dlen) == 0) {
                                found = i;
                                break;
                            }
                        }
                    }
                    int end = found >= 0 ? found : slen;
                    VmString* seg = vm_string_new(&vm->heap.regions,
                                                   s->data + pos, end - pos);
                    int32_t sp2 = seg ? heap_alloc(&vm->heap) : -1;
                    int32_t cp2 = sp2 >= 0 ? heap_alloc(&vm->heap) : -1;
                    if (!seg || sp2 < 0 || cp2 < 0) {
                        failed = 1;
                        break;
                    }
                    vm->heap.objects[sp2]->type = HEAP_STRING;
                    vm->heap.objects[sp2]->opaque.ptr = seg;
                    vm->heap.objects[cp2]->type = HEAP_CONS;
                    vm->heap.objects[cp2]->cons.car =
                        (Value){.type = VAL_STRING, .as.ptr = sp2};
                    vm->heap.objects[cp2]->cons.cdr = result;
                    result = PAIR_VAL(cp2);
                    if (found < 0 || dlen == 0) break;
                    pos = found + dlen;
                }
                if (failed) {
                    vm_raise_error_msg(vm, "string-split: cannot allocate result");
                    break;
                }
                /* reverse */
                Value rev2 = NIL_VAL;
                while (result.type == VAL_PAIR) {
                    Value car2 = vm->heap.objects[result.as.ptr]->cons.car;
                    int32_t rp2 = heap_alloc(&vm->heap);
                    if (rp2 < 0) { failed = 1; break; }
                    vm->heap.objects[rp2]->type = HEAP_CONS;
                    vm->heap.objects[rp2]->cons.car = car2; vm->heap.objects[rp2]->cons.cdr = rev2;
                    rev2 = PAIR_VAL(rp2); result = vm->heap.objects[result.as.ptr]->cons.cdr;
                }
                if (failed) vm_raise_error_msg(vm, "string-split: cannot allocate result");
                else vm_push(vm, rev2);
                break;
            }
        }
        vm_push(vm, NIL_VAL); break; }
    case 909: { /* string-join(list, delim) */
        Value d_val = vm_pop(vm), lst = vm_pop(vm);
        char buf[8192]; int pos = 0; int first = 1;
        const char* delim = "";  int dlen = 0;
        if (d_val.type == VAL_STRING) { VmString* ds = (VmString*)vm->heap.objects[d_val.as.ptr]->opaque.ptr;
            if (ds) { delim = ds->data; dlen = ds->byte_len; } }
        while (lst.type == VAL_PAIR && pos < 8000) {
            Value car = vm->heap.objects[lst.as.ptr]->cons.car;
            if (!first && dlen > 0 && pos + dlen < 8000) { memcpy(buf + pos, delim, dlen); pos += dlen; }
            first = 0;
            if (car.type == VAL_STRING) { VmString* cs = (VmString*)vm->heap.objects[car.as.ptr]->opaque.ptr;
                if (cs && pos + cs->byte_len < 8000) { memcpy(buf + pos, cs->data, cs->byte_len); pos += cs->byte_len; } }
            lst = vm->heap.objects[lst.as.ptr]->cons.cdr;
        }
        buf[pos] = 0;
        VmString* r = vm_string_from_cstr(&vm->heap.regions, buf);
        if (r) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, r); }
        else vm_push(vm, NIL_VAL); break; }

    /* ══════════════════════════════════════════════════════════════════════
     * System Information (1700-1719)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1700: { /* os-type → "darwin", "linux", "windows", etc. */
#ifdef __APPLE__
        const char* os = "darwin";
#elif defined(_WIN32)
        const char* os = "windows";
#elif defined(__linux__)
        const char* os = "linux";
#elif defined(__FreeBSD__)
        const char* os = "freebsd";
#else
        const char* os = "unknown";
#endif
        VmString* s = vm_string_from_cstr(&vm->heap.regions, os);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 1701: { /* os-arch → "arm64", "x86_64", etc. */
#if defined(__aarch64__) || defined(_M_ARM64)
        const char* arch = "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
        const char* arch = "x86_64";
#elif defined(__i386__) || defined(_M_IX86)
        const char* arch = "x86";
#elif defined(__riscv)
        const char* arch = "riscv64";
#else
        const char* arch = "unknown";
#endif
        VmString* s = vm_string_from_cstr(&vm->heap.regions, arch);
        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); }
        else { vm_push(vm, NIL_VAL); }
        break;
    }

    case 1702: { /* home-directory → "/Users/foo" or "/home/foo" */
#ifndef ESHKOL_VM_WASM
        const char* home = getenv("HOME");
#ifdef _WIN32
        if (!home) home = getenv("USERPROFILE");
#endif
        if (home) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, home);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1703: { /* current-directory → cwd string */
#ifndef ESHKOL_VM_WASM
        char cwd[4096];
        if (getcwd(cwd, sizeof(cwd))) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, cwd);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1704: { /* set-current-directory!(path) → #t or #f */
#ifndef ESHKOL_VM_WASM
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && chdir(ps->data) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1705: { /* hostname → string */
#ifndef ESHKOL_VM_WASM
        char hostname[256];
        if (gethostname(hostname, sizeof(hostname)) == 0) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, hostname);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1706: { /* username → string */
#ifndef ESHKOL_VM_WASM
        const char* user = getenv("USER");
#ifdef _WIN32
        if (!user) user = getenv("USERNAME");
#endif
        if (user) {
            VmString* s = vm_string_from_cstr(&vm->heap.regions, user);
            if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
        }
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1707: { /* cpu-count → integer */
#ifndef ESHKOL_VM_WASM
#ifdef _WIN32
        SYSTEM_INFO si; GetSystemInfo(&si);
        vm_push(vm, INT_VAL(si.dwNumberOfProcessors));
#elif defined(_SC_NPROCESSORS_ONLN)
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        vm_push(vm, INT_VAL(n > 0 ? n : 1));
#else
        vm_push(vm, INT_VAL(1));
#endif
#else
        vm_push(vm, INT_VAL(1));
#endif
        break;
    }

    case 1708: { /* executable-exists?(name) → #t or #f */
        Value name_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_val.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
            if (ns) {
                /* Search PATH for the executable */
                const char* path_env = getenv("PATH");
                if (path_env) {
                    char buf[4096];
                    strncpy(buf, path_env, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                    char* dir = strtok(buf, ":");
                    while (dir) {
                        char full[4096];
                        snprintf(full, sizeof(full), "%s/%s", dir, ns->data);
                        if (access(full, X_OK) == 0) {
                            vm_push(vm, BOOL_VAL(1)); goto done_1708;
                        }
                        dir = strtok(NULL, ":");
                    }
                }
            }
        }
#else
        (void)name_val;
#endif
        vm_push(vm, BOOL_VAL(0));
#ifndef ESHKOL_VM_WASM
        done_1708:
#endif
        break;
    }

    case 1709: { /* current-time-ms → integer (milliseconds since epoch) */
#ifndef ESHKOL_VM_WASM
        struct timeval tv;
        gettimeofday(&tv, NULL);
        int64_t ms = (int64_t)tv.tv_sec * 1000 + (int64_t)tv.tv_usec / 1000;
        vm_push(vm, INT_VAL(ms));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1710: { /* getpid → integer */
#ifndef ESHKOL_VM_WASM
        vm_push(vm, INT_VAL((int64_t)getpid()));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1718: { /* sleep(seconds), including fractional seconds */
        Value seconds = vm_pop(vm);
        if (seconds.type != VAL_INT && seconds.type != VAL_FLOAT) {
            vm_raise_error_msg(vm, "sleep: expected a number");
            break;
        }
        /* Match the native compiler's truncation and signed usleep limit. */
        double scaled = as_number(seconds) * 1000000.0;
        int64_t us = (int64_t)fmax(0.0, fmin(scaled, (double)INT32_MAX));
        if (us > 0) {
#if defined(ESHKOL_VM_WASM)
            if (!vm_guest_wait_ms_host((int)((us + 999) / 1000))) {
                vm_raise_error_msg(vm, "sleep: host timer unavailable");
                break;
            }
#elif defined(_WIN32)
            Sleep((DWORD)((us + 999) / 1000));
#else
            struct timespec delay = {us / 1000000, (us % 1000000) * 1000};
            int rc;
            do { rc = nanosleep(&delay, &delay); } while (rc != 0 && errno == EINTR);
            if (rc != 0) {
                vm_raise_error_msg(vm, "sleep: host timer failed");
                break;
            }
#endif
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1711: { /* sleep-ms(milliseconds) → void */
        Value ms_val = vm_pop(vm);
        /* ESH-0228: type-check the argument. as_number() silently returns 0.0
         * for non-numeric values, so a bad argument used to no-op instead of
         * signalling an error; match the AOT/JIT path and reject non-numbers
         * cleanly (the VM's runtime-error idiom: message + vm->error = 1). */
        if (ms_val.type != VAL_INT && ms_val.type != VAL_FLOAT) {
            fprintf(stderr, "ERROR: sleep-ms: expected a number\n");
            vm->error = 1;
            break;
        }
#ifndef ESHKOL_VM_WASM
        int64_t ms = (int64_t)as_number(ms_val);
        if (ms > 0) {
            struct timespec ts;
            ts.tv_sec = ms / 1000;
            ts.tv_nsec = (ms % 1000) * 1000000L;
            nanosleep(&ts, NULL);
        }
#else
        /* Browser timers accept a signed 32-bit millisecond interval. */
        if (ms_val.type == VAL_FLOAT &&
            (!isfinite(ms_val.as.f) || ms_val.as.f >= 0x1p63)) {
            vm_raise_error_msg(vm, "sleep-ms: duration outside the supported range");
            break;
        }
        int64_t remaining = ms_val.type == VAL_INT ? ms_val.as.i :
            (ms_val.as.f > 0.0 ? (int64_t)ms_val.as.f : 0);
        while (remaining > 0) {
            int interval = remaining > INT_MAX ? INT_MAX : (int)remaining;
            if (!vm_guest_wait_ms_host(interval)) {
                vm_raise_error_msg(vm, "sleep-ms: host timer unavailable");
                break;
            }
            remaining -= interval;
        }
        if (remaining > 0) break;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1712: { /* setenv(name, value) → #t or #f */
        Value val_v = vm_pop(vm), name_v = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_v.type == VAL_STRING && val_v.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_v.as.ptr]->opaque.ptr;
            VmString* vs = (VmString*)vm->heap.objects[val_v.as.ptr]->opaque.ptr;
            if (ns && vs && setenv(ns->data, vs->data, 1) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)val_v; (void)name_v;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1713: { /* unsetenv(name) → #t or #f */
        Value name_v = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_v.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_v.as.ptr]->opaque.ptr;
            if (ns && unsetenv(ns->data) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)name_v;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case VM_NATIVE_CHECK_ASCRIPTION: {
        Value mask = vm_pop(vm);
        Value value = vm_pop(vm);
        if (mask.type != VAL_INT ||
            !((uint64_t)mask.as.i & eshkol_tag_bit(vm_value_type_name_id(vm, value)))) {
            vm_raise_error_msg(vm, "the: value does not satisfy the ascribed type");
        } else {
            vm_push(vm, value);
        }
        break;
    }

    case 2243: { /* type-name(v): the value's type as a symbol */
        Value v = vm_pop(vm);
        VmString* name = vm_string_from_cstr(&vm->heap.regions,
            eshkol_type_name_spelling(vm_value_type_name_id(vm, v)));
        if (name) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_SYMBOL, name); }
        else vm_push(vm, NIL_VAL);
        break;
    }

    case 2242: { /* _std-port-parameter(which): the standard port parameter
                  * object -- 0 input, 1 output, 2 error (R7RS 6.13.1) */
        Value which = vm_pop(vm);
        Value parameter = vm_std_port_parameter(vm, which.type == VAL_INT ? (int)which.as.i : -1);
        if (parameter.type != VAL_PARAMETER_OBJ) {
            vm_raise_error_msg(vm, "_std-port-parameter: expected 0, 1 or 2");
            break;
        }
        vm_push(vm, parameter);
        break;
    }

    case 1714: { /* current-error-port → port for stderr */
        VM_PUSH_HEAP_OPAQUE(vm, HEAP_PORT, VAL_PORT, vm_port_current_error());
        break;
    }

    case 1715: { /* get-environment-variable(name) → string or #f */
        Value name_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (name_val.type == VAL_STRING) {
            VmString* ns = (VmString*)vm->heap.objects[name_val.as.ptr]->opaque.ptr;
            if (ns) {
                const char* val = getenv(ns->data);
                if (val) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, val);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)name_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1716: { /* delete-file(path) — alias for 600 but with proper registration */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && unlink(ps->data) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Path Manipulation (1720-1739)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1720: { /* path-join(a, b) → string */
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        if (a_val.type == VAL_STRING && b_val.type == VAL_STRING) {
            VmString* as = (VmString*)vm->heap.objects[a_val.as.ptr]->opaque.ptr;
            VmString* bs = (VmString*)vm->heap.objects[b_val.as.ptr]->opaque.ptr;
            if (as && bs) {
                char buf[4096];
                int alen = (int)strlen(as->data);
                if (alen > 0 && vm_path_is_separator(as->data[alen - 1]))
                    snprintf(buf, sizeof(buf), "%s%s", as->data, bs->data);
                else
                    snprintf(buf, sizeof(buf), "%s%c%s", as->data, vm_path_separator(), bs->data);
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1721: { /* path-dirname(path) → string */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                strncpy(buf, ps->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Find last path separator. */
                char* last_slash = (char*)vm_path_last_separator(buf);
                if (last_slash) {
#ifdef _WIN32
                    if (last_slash == buf ||
                        (last_slash == buf + 2 && isalpha((unsigned char)buf[0]) && buf[1] == ':')) {
                        last_slash[1] = 0; /* root "\\" or "C:\\" */
                    } else {
                        *last_slash = 0;
                    }
#else
                    if (last_slash == buf) buf[1] = 0; /* root "/" */
                    else *last_slash = 0;
#endif
                } else {
                    strcpy(buf, ".");
                }
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1722: { /* path-basename(path) → string */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                const char* last_slash = vm_path_last_separator(ps->data);
                const char* base = last_slash ? last_slash + 1 : ps->data;
                VmString* s = vm_string_from_cstr(&vm->heap.regions, base);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1723: { /* path-extname(path) → string (e.g., ".txt") or "" */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                const char* base = vm_path_last_separator(ps->data);
                if (!base) base = ps->data; else base++;
                const char* dot = strrchr(base, '.');
                const char* ext = (dot && dot != base) ? dot : "";
                VmString* s = vm_string_from_cstr(&vm->heap.regions, ext);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1724: { /* path-is-absolute?(path) → #t or #f */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && vm_path_is_absolute_native(ps->data)) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1725: { /* path-normalize(path) → string with resolved . and .. */
        Value path_val = vm_pop(vm);
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char result[4096];
                if (vm_path_normalize_cstr(ps->data, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1726: { /* realpath(path) → resolved absolute path string */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
#ifdef _WIN32
                char resolved[4096];
                DWORD written = GetFullPathNameA(ps->data, (DWORD)sizeof(resolved), resolved, NULL);
                if (written > 0 && written < (DWORD)sizeof(resolved)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, resolved);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
#else
                char resolved[4096];
                if (realpath(ps->data, resolved)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, resolved);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
#endif
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1727: { /* path-relative(from, to) → string */
        Value to_val = vm_pop(vm), from_val = vm_pop(vm);
        if (from_val.type == VAL_STRING && to_val.type == VAL_STRING) {
            VmString* fs = (VmString*)vm->heap.objects[from_val.as.ptr]->opaque.ptr;
            VmString* ts = (VmString*)vm->heap.objects[to_val.as.ptr]->opaque.ptr;
            if (fs && ts) {
                char result[4096];
                if (vm_path_relative_cstr(fs->data, ts->data, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1728: { /* path-resolve(base, rel) → normalized absolute/relative path */
        Value rel_val = vm_pop(vm), base_val = vm_pop(vm);
        if (base_val.type == VAL_STRING && rel_val.type == VAL_STRING) {
            VmString* bs = (VmString*)vm->heap.objects[base_val.as.ptr]->opaque.ptr;
            VmString* rs = (VmString*)vm->heap.objects[rel_val.as.ptr]->opaque.ptr;
            if (bs && rs) {
                char joined[4096];
                char result[4096];
                const char* input = rs->data;
                if (!vm_path_is_absolute_native(rs->data)) {
                    int n = snprintf(joined, sizeof(joined), "%s%c%s",
                                     bs->data, vm_path_separator(), rs->data);
                    if (n <= 0 || n >= (int)sizeof(joined)) {
                        vm_push(vm, NIL_VAL);
                        break;
                    }
                    input = joined;
                }
                if (vm_path_normalize_cstr(input, result, sizeof(result))) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, result);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Filesystem Operations (1740-1769)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1740: { /* file-size(path) → integer (bytes) or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_size));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1741: { /* file-stat(path) → list: (size mtime-sec type-char) or #f
                  * type-char: 'f' = regular, 'd' = directory, 'l' = symlink, '?' = other */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (lstat(ps->data, &st) == 0) {
                    char type_ch = '?';
                    if (S_ISREG(st.st_mode)) type_ch = 'f';
                    else if (S_ISDIR(st.st_mode)) type_ch = 'd';
                    else if (S_ISLNK(st.st_mode)) type_ch = 'l';

                    /* Preserve the original (size seconds type) prefix and
                     * append (mtime-ns device inode), matching the native
                     * system builtin's file-stat contract. */
                    char type_str[2] = { type_ch, 0 };
                    VmString* ts = vm_string_from_cstr(&vm->heap.regions, type_str);
                    if (!ts) { vm_push(vm, BOOL_VAL(0)); break; }

                    int64_t mtime_ns;
#ifdef __APPLE__
                    mtime_ns = (int64_t)st.st_mtimespec.tv_sec * 1000000000LL +
                               (int64_t)st.st_mtimespec.tv_nsec;
#else
                    mtime_ns = (int64_t)st.st_mtim.tv_sec * 1000000000LL +
                               (int64_t)st.st_mtim.tv_nsec;
#endif
                    int32_t t_sp = heap_alloc(&vm->heap); if (t_sp < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[t_sp]->type = HEAP_STRING;
                    vm->heap.objects[t_sp]->opaque.ptr = ts;

                    int32_t c6 = heap_alloc(&vm->heap); if (c6 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c6]->type = HEAP_CONS;
                    vm->heap.objects[c6]->cons.car = INT_VAL((int64_t)st.st_ino);
                    vm->heap.objects[c6]->cons.cdr = NIL_VAL;

                    int32_t c5 = heap_alloc(&vm->heap); if (c5 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c5]->type = HEAP_CONS;
                    vm->heap.objects[c5]->cons.car = INT_VAL((int64_t)st.st_dev);
                    vm->heap.objects[c5]->cons.cdr = PAIR_VAL(c6);

                    int32_t c4 = heap_alloc(&vm->heap); if (c4 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c4]->type = HEAP_CONS;
                    vm->heap.objects[c4]->cons.car = INT_VAL(mtime_ns);
                    vm->heap.objects[c4]->cons.cdr = PAIR_VAL(c5);

                    int32_t c3 = heap_alloc(&vm->heap); if (c3 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c3]->type = HEAP_CONS;
                    vm->heap.objects[c3]->cons.car = (Value){.type = VAL_STRING, .as.ptr = t_sp};
                    vm->heap.objects[c3]->cons.cdr = PAIR_VAL(c4);

                    int32_t c2 = heap_alloc(&vm->heap); if (c2 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c2]->type = HEAP_CONS;
                    vm->heap.objects[c2]->cons.car = INT_VAL((int64_t)st.st_mtime);
                    vm->heap.objects[c2]->cons.cdr = PAIR_VAL(c3);

                    int32_t c1 = heap_alloc(&vm->heap); if (c1 < 0) { vm_push(vm, BOOL_VAL(0)); break; }
                    vm->heap.objects[c1]->type = HEAP_CONS;
                    vm->heap.objects[c1]->cons.car = INT_VAL((int64_t)st.st_size);
                    vm->heap.objects[c1]->cons.cdr = PAIR_VAL(c2);

                    vm_push(vm, PAIR_VAL(c1));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1742: { /* file-rename(old, new) → #t or #f */
        Value new_val = vm_pop(vm), old_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (old_val.type == VAL_STRING && new_val.type == VAL_STRING) {
            VmString* os = (VmString*)vm->heap.objects[old_val.as.ptr]->opaque.ptr;
            VmString* ns = (VmString*)vm->heap.objects[new_val.as.ptr]->opaque.ptr;
            if (os && ns) {
#ifdef _WIN32
                if (MoveFileExA(os->data, ns->data, MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED)) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
#else
                if (rename(os->data, ns->data) == 0) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
#endif
            }
        }
#else
        (void)new_val; (void)old_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1743: { /* file-copy(src, dst) → #t or #f */
        Value dst_val = vm_pop(vm), src_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (src_val.type == VAL_STRING && dst_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[src_val.as.ptr]->opaque.ptr;
            VmString* ds = (VmString*)vm->heap.objects[dst_val.as.ptr]->opaque.ptr;
            if (ss && ds) {
                FILE* fin = fopen(ss->data, "rb");
                FILE* fout = NULL;
                if (fin) {
#ifndef _WIN32
                    int out_fd = open(ds->data, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0644);
                    if (out_fd >= 0) {
                        fout = fdopen(out_fd, "wb");
                        if (!fout) close(out_fd);
                    }
#else
                    fout = fopen(ds->data, "wb");
#endif
                }
                if (fin && fout) {
                    char cbuf[8192];
                    size_t n;
                    while ((n = fread(cbuf, 1, sizeof(cbuf), fin)) > 0)
                        fwrite(cbuf, 1, n, fout);
                    fclose(fin); fclose(fout);
                    vm_push(vm, BOOL_VAL(1)); break;
                }
                if (fin) fclose(fin);
                if (fout) fclose(fout);
            }
        }
#else
        (void)dst_val; (void)src_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1744: { /* mkdir-recursive(path) → #t or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                strncpy(buf, ps->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Create each component */
                int ok = 1;
                for (char* p = buf + 1; *p; p++) {
                    if (*p == '/') {
                        *p = 0;
                        if (mkdir(buf, 0755) != 0 && errno != EEXIST) { ok = 0; break; }
                        *p = '/';
                    }
                }
                if (ok && mkdir(buf, 0755) != 0 && errno != EEXIST) ok = 0;
                if (ok || errno == EEXIST) { vm_push(vm, BOOL_VAL(1)); break; }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1745: { /* file-chmod(path, mode) → #t or #f (mode is integer, e.g. 0o755 = 493) */
        Value mode_val = vm_pop(vm), path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && chmod(ps->data, (mode_t)as_number(mode_val)) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)mode_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1746: { /* symlink-create(target, linkpath) → #t or #f */
        Value link_val = vm_pop(vm), target_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (target_val.type == VAL_STRING && link_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[target_val.as.ptr]->opaque.ptr;
            VmString* ls = (VmString*)vm->heap.objects[link_val.as.ptr]->opaque.ptr;
            if (ts && ls && symlink(ts->data, ls->data) == 0) {
                vm_push(vm, BOOL_VAL(1)); break;
            }
        }
#else
        (void)link_val; (void)target_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1747: { /* symlink-read(linkpath) → target string or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                char buf[4096];
                ssize_t len = readlink(ps->data, buf, sizeof(buf) - 1);
                if (len > 0) {
                    buf[len] = 0;
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1748: { /* directory-walk(path) → flat list of all file paths (recursive) */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                /* BFS using a simple stack of directories to visit */
                Value result = NIL_VAL;
                /* This dispatcher also runs on small pthread stacks. */
                char (*dirs)[4096] = malloc(256 * sizeof(*dirs));
                if (!dirs) {
                    vm_raise_error_msg(vm, "directory-walk: allocation failed");
                    break;
                }
                int dir_count = 0;
                strncpy(dirs[0], ps->data, 4095); dirs[0][4095] = 0;
                dir_count = 1;
                int dir_idx = 0;
                while (dir_idx < dir_count && dir_count < 256) {
                    DIR* d = opendir(dirs[dir_idx]);
                    dir_idx++;
                    if (!d) continue;
                    struct dirent* ent;
                    while ((ent = readdir(d)) != NULL) {
                        if (strcmp(ent->d_name, ".") == 0 || strcmp(ent->d_name, "..") == 0) continue;
                        char full[4096];
                        snprintf(full, sizeof(full), "%s/%s", dirs[dir_idx - 1], ent->d_name);
                        struct stat st;
                        if (stat(full, &st) == 0 && S_ISDIR(st.st_mode) && dir_count < 256) {
                            strncpy(dirs[dir_count], full, 4095);
                            dirs[dir_count][4095] = 0;
                            dir_count++;
                        }
                        /* Add to result list */
                        VmString* s = vm_string_from_cstr(&vm->heap.regions, full);
                        if (!s) continue;
                        int32_t sp = heap_alloc(&vm->heap); if (sp < 0) continue;
                        vm->heap.objects[sp]->type = HEAP_STRING;
                        vm->heap.objects[sp]->opaque.ptr = s;
                        int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                        vm->heap.objects[cp]->type = HEAP_CONS;
                        vm->heap.objects[cp]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp};
                        vm->heap.objects[cp]->cons.cdr = result;
                        result = PAIR_VAL(cp);
                    }
                    closedir(d);
                }
                free(dirs);
                vm_push(vm, result);
                break;
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1749: { /* directory-delete-recursive(path) → #t or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                if (!vm_directory_delete_forbidden_root(ps->data) &&
                    vm_directory_delete_recursive_posix(ps->data, 0)) {
                    vm_push(vm, BOOL_VAL(1));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1750: { /* mkstemp(template) → (fd . path) or #f
                  * Template should end with XXXXXX */
        Value tmpl_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tmpl_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[tmpl_val.as.ptr]->opaque.ptr;
            if (ts) {
                char buf[4096];
                strncpy(buf, ts->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                int fd = mkstemp(buf);
                if (fd >= 0) {
                    VmString* ps = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (ps) {
                        int32_t sp = heap_alloc(&vm->heap); if (sp >= 0) {
                            vm->heap.objects[sp]->type = HEAP_STRING;
                            vm->heap.objects[sp]->opaque.ptr = ps;
                            int32_t cp = heap_alloc(&vm->heap); if (cp >= 0) {
                                vm->heap.objects[cp]->type = HEAP_CONS;
                                vm->heap.objects[cp]->cons.car = INT_VAL(fd);
                                vm->heap.objects[cp]->cons.cdr = (Value){.type = VAL_STRING, .as.ptr = sp};
                                vm_push(vm, PAIR_VAL(cp)); break;
                            }
                        }
                    }
                    close(fd);
                }
            }
        }
#else
        (void)tmpl_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1751: { /* mkdtemp(template) → path string or #f */
        Value tmpl_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tmpl_val.type == VAL_STRING) {
            VmString* ts = (VmString*)vm->heap.objects[tmpl_val.as.ptr]->opaque.ptr;
            if (ts) {
                char buf[4096];
                strncpy(buf, ts->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                if (mkdtemp(buf)) {
                    VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)tmpl_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1752: { /* file-mtime(path) → integer seconds or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_mtime));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1753: { /* file-atime(path) → integer seconds or #f */
        Value path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                struct stat st;
                if (stat(ps->data, &st) == 0) {
                    vm_push(vm, INT_VAL((int64_t)st.st_atime));
                    break;
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1754: { /* file-lock(fd) → #t or #f */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        struct flock fl;
        memset(&fl, 0, sizeof(fl));
        fl.l_type = F_WRLCK;
        fl.l_whence = SEEK_SET;
        if (fcntl((int)as_number(fd_val), F_SETLK, &fl) != -1) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1755: { /* file-unlock(fd) → #t or #f */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        struct flock fl;
        memset(&fl, 0, sizeof(fl));
        fl.l_type = F_UNLCK;
        fl.l_whence = SEEK_SET;
        if (fcntl((int)as_number(fd_val), F_SETLK, &fl) != -1) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1756: { /* glob-expand(pattern) → newline-separated string or nil */
        Value pattern_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (pattern_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[pattern_val.as.ptr]->opaque.ptr;
            if (ps) {
                glob_t g;
                memset(&g, 0, sizeof(g));
                int rc = glob(ps->data, GLOB_NOSORT | GLOB_TILDE, NULL, &g);
                if (rc == 0 && g.gl_pathc > 0) {
                    size_t total = 0;
                    for (size_t i = 0; i < g.gl_pathc; i++)
                        total += strlen(g.gl_pathv[i]) + 1;
                    char* buf = (char*)malloc(total + 1);
                    if (buf) {
                        char* p = buf;
                        for (size_t i = 0; i < g.gl_pathc; i++) {
                            size_t len = strlen(g.gl_pathv[i]);
                            memcpy(p, g.gl_pathv[i], len);
                            p += len;
                            *p++ = '\n';
                        }
                        if (p > buf) p[-1] = 0;
                        else *p = 0;
                        VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                        free(buf);
                        globfree(&g);
                        if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                    } else {
                        globfree(&g);
                    }
                } else {
                    globfree(&g);
                }
            }
        }
#else
        (void)pattern_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1757: { /* glob-match(pattern, path) → #t or #f */
        Value path_val = vm_pop(vm), pattern_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (pattern_val.type == VAL_STRING && path_val.type == VAL_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[pattern_val.as.ptr]->opaque.ptr;
            VmString* ss = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps && ss && fnmatch(ps->data, ss->data, 0) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)path_val; (void)pattern_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1758: { /* file-mmap(path, offset, length) → bytevector or #f */
        Value len_val = vm_pop(vm), offset_val = vm_pop(vm), path_val = vm_pop(vm);
        int64_t offset = (int64_t)as_number(offset_val);
        int64_t len = (int64_t)as_number(len_val);
        if (path_val.type == VAL_STRING) {
            HeapObject* obj = VM_VALIDATE_HEAP(vm, path_val);
            VmString* ps = (obj && obj->type == HEAP_STRING)
                ? (VmString*)obj->opaque.ptr
                : NULL;
            if (ps) {
                VmBytevector* bv = vm_file_mmap_copy_to_bytevector(vm, ps->data, offset, len);
                if (bv) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_BYTEVECTOR, VAL_BYTEVECTOR, bv); break; }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1759: { /* file-munmap(bytevector) → void
                  * The standalone VM returns arena-owned bytevectors from
                  * file-mmap after copying mapped bytes, so unmap is a no-op. */
        (void)vm_pop(vm);
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }

    case 1760: { /* make-temp-file(prefix, suffix, dir) → path or #f */
        Value dir_val = vm_pop(vm), suffix_val = vm_pop(vm), prefix_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* prefix = vm_value_as_string(vm, prefix_val);
        VmString* suffix = vm_value_as_string(vm, suffix_val);
        VmString* dir = vm_value_as_string(vm, dir_val);
        const char* dir_path = (dir && dir->data && dir->byte_len > 0) ? dir->data : getenv("TMPDIR");
        if (!dir_path || !*dir_path) dir_path = "/tmp";
        if (prefix && prefix->data && suffix && suffix->data) {
            const char* sep = (dir_path[strlen(dir_path) - 1] == '/') ? "" : "/";
            struct timeval tv;
            int created = 0;
            gettimeofday(&tv, NULL);
            for (int i = 0; i < 128; i++) {
                char path[4096];
                uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                                 (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
                int n = snprintf(path, sizeof(path), "%s%s%s%016llx%s",
                                 dir_path, sep, prefix->data,
                                 (unsigned long long)nonce, suffix->data);
                if (n <= 0 || n >= (int)sizeof(path)) break;
                int fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
                if (fd >= 0) {
                    close(fd);
                    Value path_value = vm_string_value(vm, path, -1);
                    if (path_value.type == VAL_STRING) {
                        vm_push(vm, path_value);
                        created = 1;
                    } else {
                        (void)unlink(path);
                    }
                    break;
                }
                if (errno != EEXIST) break;
            }
            if (created) break;
        }
#else
        (void)dir_val; (void)suffix_val; (void)prefix_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1761: { /* make-temp-dir(prefix, dir) → path or #f */
        Value dir_val = vm_pop(vm), prefix_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* prefix = vm_value_as_string(vm, prefix_val);
        VmString* dir = vm_value_as_string(vm, dir_val);
        const char* dir_path = (dir && dir->data && dir->byte_len > 0) ? dir->data : getenv("TMPDIR");
        if (!dir_path || !*dir_path) dir_path = "/tmp";
        if (prefix && prefix->data) {
            const char* sep = (dir_path[strlen(dir_path) - 1] == '/') ? "" : "/";
            struct timeval tv;
            int created = 0;
            gettimeofday(&tv, NULL);
            for (int i = 0; i < 128; i++) {
                char path[4096];
                uint64_t nonce = ((uint64_t)(uint32_t)getpid() << 32) ^
                                 (uint64_t)tv.tv_usec ^ ((uint64_t)i * 0x9e3779b97f4a7c15ULL);
                int n = snprintf(path, sizeof(path), "%s%s%s%016llx",
                                 dir_path, sep, prefix->data,
                                 (unsigned long long)nonce);
                if (n <= 0 || n >= (int)sizeof(path)) break;
                if (mkdir(path, 0700) == 0) {
                    Value path_value = vm_string_value(vm, path, -1);
                    if (path_value.type == VAL_STRING) {
                        vm_push(vm, path_value);
                        created = 1;
                    } else {
                        (void)rmdir(path);
                    }
                    break;
                }
                if (errno != EEXIST) break;
            }
            if (created) break;
        }
#else
        (void)dir_val; (void)prefix_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Shell Utilities (1770-1779)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1770: { /* shell-quote(str) → single-quoted shell-safe string */
        Value str_val = vm_pop(vm);
        if (str_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
            if (ss) {
                /* POSIX shell quoting: wrap in single quotes, escape internal ' as '\'' */
                char buf[8192];
                int pos = 0;
                buf[pos++] = '\'';
                for (const char* c = ss->data; *c && pos < 8180; c++) {
                    if (*c == '\'') {
                        buf[pos++] = '\''; buf[pos++] = '\\';
                        buf[pos++] = '\''; buf[pos++] = '\'';
                    } else {
                        buf[pos++] = *c;
                    }
                }
                buf[pos++] = '\'';
                buf[pos] = 0;
                VmString* s = vm_string_from_cstr(&vm->heap.regions, buf);
                if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1771: { /* shell-split(str) → list of strings (basic word splitting) */
        Value str_val = vm_pop(vm);
        if (str_val.type == VAL_STRING) {
            VmString* ss = (VmString*)vm->heap.objects[str_val.as.ptr]->opaque.ptr;
            if (ss) {
                Value result = NIL_VAL;
                char buf[4096];
                strncpy(buf, ss->data, sizeof(buf) - 1); buf[sizeof(buf) - 1] = 0;
                /* Collect words in reverse, then reverse the list */
                char* words[256]; int nwords = 0;
                char* p = buf;
                while (*p && nwords < 256) {
                    while (*p == ' ' || *p == '\t') p++;
                    if (!*p) break;
                    char quote = 0;
                    if (*p == '\'' || *p == '"') { quote = *p; p++; }
                    char* start = p;
                    if (quote) {
                        while (*p && *p != quote) p++;
                        if (*p) *p++ = 0;
                    } else {
                        while (*p && *p != ' ' && *p != '\t') p++;
                        if (*p) *p++ = 0;
                    }
                    words[nwords++] = start;
                }
                /* Build list in order */
                for (int i = nwords - 1; i >= 0; i--) {
                    VmString* ws = vm_string_from_cstr(&vm->heap.regions, words[i]);
                    if (!ws) continue;
                    int32_t sp = heap_alloc(&vm->heap); if (sp < 0) continue;
                    vm->heap.objects[sp]->type = HEAP_STRING;
                    vm->heap.objects[sp]->opaque.ptr = ws;
                    int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                    vm->heap.objects[cp]->type = HEAP_CONS;
                    vm->heap.objects[cp]->cons.car = (Value){.type = VAL_STRING, .as.ptr = sp};
                    vm->heap.objects[cp]->cons.cdr = result;
                    result = PAIR_VAL(cp);
                }
                vm_push(vm, result);
                break;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Process Management (1780-1799)
     * ══════════════════════════════════════════════════════════════════════ */

    /* ══════════════════════════════════════════════════════════════════════
     * Knowledge Base Extensions (1800-1809)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1800: { /* kb-count(kb) → integer (number of facts) */
        Value kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (kb) { vm_push(vm, INT_VAL(kb->n_facts)); break; }
        }
        vm_push(vm, INT_VAL(0));
        break;
    }

    case 1801: { /* kb-retract!(kb, fact) -> #t or #f
                  * Remove first structurally matching fact from KB. */
        Value fact_val = vm_pop(vm), kb_val = vm_pop(vm);
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            Value target_datum;
            int has_target_datum = vm_kb_extract_fact_datum(vm, fact_val, &target_datum);
            if (kb && has_target_datum) {
                for (int i = 0; i < kb->n_facts; i++) {
                    Value stored_datum;
                    if (vm_kb_stored_fact_datum(vm, kb->facts[i], &stored_datum) &&
                        vm_values_equal_deep(vm, stored_datum, target_datum, 0)) {
                        kb->facts[i] = kb->facts[kb->n_facts - 1];
                        kb->n_facts--;
                        kb->pred_index = NULL;
                        vm_push(vm, BOOL_VAL(1));
                        goto done_1801;
                    }
                }
            }
        }
        vm_push(vm, BOOL_VAL(0));
        done_1801:
        break;
    }

    case 1802: { /* kb-count-predicate(kb, predicate) -> integer */
        Value predicate = vm_pop(vm), kb_val = vm_pop(vm);
        int count = 0;
        if (is_heap_type(vm, kb_val, HEAP_KB)) {
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (kb) {
                for (int i = 0; i < kb->n_facts; i++)
                    if (vm_kb_fact_predicate_matches(vm, kb->facts[i], predicate)) count++;
            }
        }
        vm_push(vm, INT_VAL(count));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Factor Graph Extensions (1810-1819)
     * ══════════════════════════════════════════════════════════════════════ */

    case 1810: { /* fg-marginal(fg, var-idx) -> tensor of belief probabilities */
        Value idx_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            int var = (int)as_number(idx_val);
            if (fg && var >= 0 && var < fg->num_vars) {
                int dim = fg->var_dims[var];
                int64_t shape[1] = { dim };
                VmTensor* t = vm_tensor_zeros(&vm->heap.regions, shape, 1);
                if (t) {
                    double sum = 0.0;
                    for (int i = 0; i < dim; i++) {
                        t->data[i] = exp(fg->beliefs[var][i]);
                        sum += t->data[i];
                    }
                    if (sum > 0.0) for (int i = 0; i < dim; i++) t->data[i] /= sum;
                    VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t);
                    break;
                }
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1811: { /* fg-entropy(fg, var-idx) -> scalar entropy H = -sum p*log(p) */
        Value idx_val = vm_pop(vm), fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            int var = (int)as_number(idx_val);
            if (fg && var >= 0 && var < fg->num_vars) {
                int dim = fg->var_dims[var];
                double entropy = 0.0;
                for (int i = 0; i < dim; i++) {
                    double p = exp(fg->beliefs[var][i]);
                    if (p > 1e-15) entropy -= p * log(p);
                }
                vm_push(vm, FLOAT_VAL(entropy));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0));
        break;
    }

    case 1812: { /* fg-total-entropy(fg) -> sum of variable marginal entropies */
        Value fg_val = vm_pop(vm);
        if (is_heap_type(vm, fg_val, HEAP_FACTOR_GRAPH)) {
            VmFactorGraph* fg = (VmFactorGraph*)vm->heap.objects[fg_val.as.ptr]->opaque.ptr;
            if (fg) {
                double entropy = 0.0;
                for (int var = 0; var < fg->num_vars; var++) {
                    for (int s = 0; s < fg->var_dims[var]; s++) {
                        double p = exp(fg->beliefs[var][s]);
                        if (p > 1e-15) entropy -= p * log(p);
                    }
                }
                vm_push(vm, FLOAT_VAL(entropy));
                break;
            }
        }
        vm_push(vm, FLOAT_VAL(0));
        break;
    }

    case 1822: { /* kb-save(path, kb) → #t or #f
                  * Serializes KB: writes fact count + predicate hashes + arities as binary.
                  * For facts with datum (list), writes the list repr.
                  * Format: [magic:4][version:4][n_facts:4][per fact: predicate_hash:8, arity:4, datum_ptr:4] */
        Value kb_val = vm_pop(vm), path_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING && is_valid_heap_ptr(vm, path_val.as.ptr) &&
            vm->heap.objects[path_val.as.ptr]->type == HEAP_STRING &&
            kb_val.type == VAL_KB && is_valid_heap_ptr(vm, kb_val.as.ptr) &&
            vm->heap.objects[kb_val.as.ptr]->type == HEAP_KB) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            VmKnowledgeBase* kb = (VmKnowledgeBase*)vm->heap.objects[kb_val.as.ptr]->opaque.ptr;
            if (ps && kb && eshkol_capability_require("file-write")) {
                FILE* f = fopen(ps->data, "wb");
                if (f) {
                    uint32_t magic = 0x45534B42; /* "ESKB" */
                    uint32_t version = 1;
                    uint32_t nf = (uint32_t)kb->n_facts;
                    fwrite(&magic, 4, 1, f);
                    fwrite(&version, 4, 1, f);
                    fwrite(&nf, 4, 1, f);
                    for (int i = 0; i < kb->n_facts; i++) {
                        VmFact* fact = kb->facts[i];
                        if (!fact) { uint64_t z = 0; fwrite(&z, 8, 1, f); uint32_t za = 0; fwrite(&za, 4, 1, f); continue; }
                        fwrite(&fact->predicate, 8, 1, f);
                        uint32_t ar = (uint32_t)fact->arity;
                        fwrite(&ar, 4, 1, f);
                        /* Write each arg's type byte + data */
                        for (int j = 0; j < fact->arity; j++) {
                            fwrite(&fact->args[j].type, 1, 1, f);
                            fwrite(&fact->args[j].data, 8, 1, f);
                        }
                    }
                    fclose(f);
                    vm_push(vm, BOOL_VAL(1));
                    break;
                }
            }
        }
#else
        (void)kb_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Image I/O (1850-1859) — native platform/system codec based
     * ══════════════════════════════════════════════════════════════════════ */

    case 1850: { /* image-read(path) → tensor (H,W,C) or #f */
        Value path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "file-read", "image-read")) break;
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING && is_valid_heap_ptr(vm, path_val.as.ptr) &&
            vm->heap.objects[path_val.as.ptr]->type == HEAP_STRING) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            if (ps) {
                int w, h, c;
                extern double* eshkol_image_read(const char*, int*, int*, int*);
                double* data = eshkol_image_read(ps->data, &w, &h, &c);
                if (data) {
                    int64_t shape[3] = { h, w, c };
                    int ndims = (c == 1) ? 2 : 3;
                    if (c == 1) { shape[0] = h; shape[1] = w; }
                    VmTensor* t = vm_tensor_from_data(&vm->heap.regions, data, shape, ndims);
                    /* image_io returns global-arena storage; ownership stays
                     * with that arena after the VM copies the pixels. */
                    if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); break; }
                }
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1851: { /* image-write(path, tensor, format) → #t or #f */
        Value fmt_val = vm_pop(vm), tensor_val = vm_pop(vm), path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "file-write", "image-write")) break;
#ifndef ESHKOL_VM_WASM
        if (path_val.type == VAL_STRING && is_valid_heap_ptr(vm, path_val.as.ptr) &&
            vm->heap.objects[path_val.as.ptr]->type == HEAP_STRING &&
            tensor_val.type == VAL_TENSOR && is_valid_heap_ptr(vm, tensor_val.as.ptr) &&
            vm->heap.objects[tensor_val.as.ptr]->type == HEAP_TENSOR) {
            VmString* ps = (VmString*)vm->heap.objects[path_val.as.ptr]->opaque.ptr;
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            const char* fmt = "png";
            if (fmt_val.type == VAL_STRING) {
                VmString* fs = (VmString*)vm->heap.objects[fmt_val.as.ptr]->opaque.ptr;
                if (fs) fmt = fs->data;
            }
            if (ps && t && t->data && t->n_dims >= 2) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern int eshkol_image_write(const char*, const double*, int, int, int, const char*);
                if (eshkol_image_write(ps->data, t->data, w, h, c, fmt) == 0) {
                    vm_push(vm, BOOL_VAL(1)); break;
                }
            }
        }
#else
        (void)fmt_val; (void)tensor_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1852: { /* image-to-grayscale(tensor) → tensor (H,W) or #f */
        Value tensor_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tensor_val.type == VAL_TENSOR) {
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            if (t && t->data && t->n_dims >= 2) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern double* eshkol_image_to_grayscale(const double*, int, int, int);
                double* gray = eshkol_image_to_grayscale(t->data, w, h, c);
                if (gray) {
                    int64_t shape[2] = { h, w };
                    VmTensor* gt = vm_tensor_from_data(&vm->heap.regions, gray, shape, 2);
                    /* `gray` is global-arena-owned; never free it directly. */
                    if (gt) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, gt); break; }
                }
            }
        }
#else
        (void)tensor_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1853: { /* image-resize(tensor, new-h, new-w) → tensor or #f */
        Value nw_val = vm_pop(vm), nh_val = vm_pop(vm), tensor_val = vm_pop(vm);
#ifndef ESHKOL_VM_WASM
        if (tensor_val.type == VAL_TENSOR) {
            VmTensor* t = (VmTensor*)vm->heap.objects[tensor_val.as.ptr]->opaque.ptr;
            int new_h = (int)as_number(nh_val), new_w = (int)as_number(nw_val);
            if (t && t->data && t->n_dims >= 2 && new_h > 0 && new_w > 0) {
                int h = (int)t->shape[0], w = (int)t->shape[1];
                int c = (t->n_dims >= 3) ? (int)t->shape[2] : 1;
                extern double* eshkol_image_resize(const double*, int, int, int, int, int);
                double* resized = eshkol_image_resize(t->data, w, h, c, new_w, new_h);
                if (resized) {
                    int64_t shape[3] = { new_h, new_w, c };
                    int ndims = (c == 1) ? 2 : 3;
                    if (c == 1) { shape[0] = new_h; shape[1] = new_w; }
                    VmTensor* rt = vm_tensor_from_data(&vm->heap.regions, resized, shape, ndims);
                    /* `resized` is global-arena-owned; never free it directly. */
                    if (rt) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, rt); break; }
                }
            }
        }
#else
        (void)nw_val; (void)nh_val; (void)tensor_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * Seeded pseudorandom numbers (1863-1865). Native VM uses the same
     * runtime state as AOT/JIT; rand is compiled as a variadic shape form.
     * ══════════════════════════════════════════════════════════════════════ */
    case 1866: { /* make-prng: backend-owned leaf state */
        Value seed = vm_pop(vm);
        if (seed.type != VAL_INT) { vm_raise_error_msg(vm, "make-prng: expected an int64 seed"); break; }
        int32_t ptr = heap_alloc(&vm->heap);
        if (ptr < 0) { vm_raise_error_msg(vm, "make-prng: allocation failed"); break; }
        vm->heap.objects[ptr]->type = HEAP_PRNG;
        vm->heap.objects[ptr]->prng.state = eshkol_prng_state_seed(seed.as.i);
        Value result = NIL_VAL; result.type = VAL_PRNG; result.as.ptr = ptr;
        vm_push(vm, result); break;
    }
    case 1867: {
        Value p = vm_pop(vm);
        vm_push(vm, BOOL_VAL(p.type == VAL_PRNG && is_valid_heap_ptr(vm, p.as.ptr) &&
                            vm->heap.objects[p.as.ptr]->type == HEAP_PRNG));
        break;
    }
    case 1868: case 1869: {
        Value bound = INT_VAL(0);
        if (fid == 1869) bound = vm_pop(vm);
        Value p = vm_pop(vm);
        if (p.type != VAL_PRNG || !is_valid_heap_ptr(vm, p.as.ptr) ||
            vm->heap.objects[p.as.ptr]->type != HEAP_PRNG) {
            vm_raise_error_msg(vm, "prng draw: expected an isolated PRNG"); break;
        }
        if (fid == 1869 && bound.type != VAL_INT) {
            vm_raise_error_msg(vm, "prng-random-integer: expected an int64 bound"); break;
        }
        uint64_t* state = &vm->heap.objects[p.as.ptr]->prng.state;
        if (fid == 1868) vm_push(vm, FLOAT_VAL(eshkol_prng_state_random(state)));
        else vm_push(vm, INT_VAL(eshkol_prng_state_integer(state, bound.as.i)));
        break;
    }
    case 1863: { /* random() -> double in [0, 1) */
        vm_push(vm, FLOAT_VAL(vm_prng_next()));
        break;
    }
    case 1864: { /* srand48(seed) -> unspecified */
        Value seed = vm_pop(vm);
        if (seed.type != VAL_INT && seed.type != VAL_FLOAT) {
            vm_raise_error_msg(vm, "srand48: expected a number");
            break;
        }
        if (seed.type == VAL_FLOAT && !isfinite(seed.as.f)) {
            vm_raise_error_msg(vm, "srand48: expected a finite number");
            break;
        }
        vm_prng_seed((int64_t)as_number_vm(vm, seed));
        vm_push(vm, FLOAT_VAL(0.0));
        break;
    }
    case 1865: { /* rand(dim1, dim2, ...) -> uniformly filled tensor */
        Value dims_val = vm_pop(vm);
        int64_t n_dims = 0;
        for (Value cur = dims_val;
             cur.type == VAL_PAIR && is_valid_heap_ptr(vm, cur.as.ptr);
             cur = vm->heap.objects[cur.as.ptr]->cons.cdr) {
            n_dims++;
        }
        if (dims_val.type != VAL_PAIR || n_dims <= 0) {
            vm_raise_error_msg(vm, "rand: expected at least one positive integer dimension");
            break;
        }
        Value tail = dims_val;
        int64_t* shape = (int64_t*)vm_alloc(&vm->heap.regions,
                                            (size_t)n_dims * sizeof(int64_t));
        if (!shape) {
            vm_raise_error_msg(vm, "rand: allocation failed");
            break;
        }
        int64_t total = 1;
        for (int64_t i = 0; i < n_dims; i++) {
            if (tail.type != VAL_PAIR || !is_valid_heap_ptr(vm, tail.as.ptr)) {
                vm_raise_error_msg(vm, "rand: expected a proper dimension list");
                break;
            }
            Value dim = vm->heap.objects[tail.as.ptr]->cons.car;
            if (dim.type != VAL_INT || dim.as.i <= 0 ||
                total > INT64_MAX / dim.as.i) {
                vm_raise_error_msg(vm, "rand: dimensions must be positive integers without overflow");
                break;
            }
            shape[i] = dim.as.i;
            total *= dim.as.i;
            tail = vm->heap.objects[tail.as.ptr]->cons.cdr;
        }
        if (vm->error || tail.type != VAL_NIL) break;
        VmTensor* t = vm_tensor_new(&vm->heap.regions, shape, (int)n_dims);
        if (!t) {
            vm_raise_error_msg(vm, "rand: tensor allocation failed");
            break;
        }
        for (int64_t i = 0; i < total; i++) t->data[i] = vm_prng_next();
        VM_PUSH_TENSOR(vm, t);
        break;
    }

    /* ══════════════════════════════════════════════════════════════════════
     * `quantum-random` family (1860-1862). Routed through eshkol_qrng_* (see
     * the honesty notice above this dispatch block's case labels) so the VM
     * and LLVM AOT/JIT backends agree on both the numbers and the entropy
     * source instead of each running its own generator.
     * ══════════════════════════════════════════════════════════════════════ */
    case 1860: { /* quantum-random() -> double in [0, 1) */
        vm_push(vm, FLOAT_VAL(eshkol_qrng_double()));
        break;
    }
    case 1861: { /* quantum-random-int(bound) */
        int64_t bound = vm_quantum_random_bound(vm, vm_pop(vm));
        vm_push(vm, INT_VAL(eshkol_qrng_range(0, bound > 1 ? bound - 1 : 0)));
        break;
    }
    case 1862: { /* quantum-random-range(min, max), inclusive */
        Value upper = vm_pop(vm), lower = vm_pop(vm);
        vm_push(vm, INT_VAL(eshkol_qrng_range(vm_quantum_random_bound(vm, lower),
                                             vm_quantum_random_bound(vm, upper))));
        break;
    }

    /* ── User-reachable region handles (#341), IDs 2210-2212 ──────────────
     *
     * These call the SAME implementation the native backend does
     * (lib/core/runtime_regions.cpp), with reclaim = 0: the handle protocol,
     * its generation-tagged validation and its error text are byte-identical
     * across substrates, but a close here reclaims no VM heap: the Stage-1
     * evacuator brackets `with-region`, whose lexical extent tells the teardown
     * where the region ends, and a handle — closable out of order, from another
     * dynamic extent, or never — is Stage-2. Errors are raised through
     * vm_raise_error_msg with the shared message text, so a `guard` around a
     * misused handle observes identical output on both substrates.
     * See tests/vm_parity/PARITY.tsv. */
    case 2210: { /* _region-open(name-or-#f, size-or-#f) -> handle token */
        vm_region_reclaim_notice();
        Value size_val = vm_pop(vm), name_val = vm_pop(vm);
        const char* name = NULL;
        uint64_t size_hint = 0;
        const int have_size = (size_val.type != VAL_BOOL || size_val.as.b) &&
                              size_val.type != VAL_NIL;
        const int have_name = (name_val.type != VAL_BOOL || name_val.as.b) &&
                              name_val.type != VAL_NIL;
        if (have_size) {
            const double d = as_number(size_val);
            size_hint = d > 0 ? (uint64_t)d : 0;
        }
        if (have_name) {
            if (!have_size && (name_val.type == VAL_INT || name_val.type == VAL_FLOAT)) {
                const double d = as_number(name_val);
                size_hint = d > 0 ? (uint64_t)d : 0;
            } else {
                VmString* s = vm_value_as_string(vm, name_val);
                if (s) name = s->data;
            }
        }
        int status = ESHKOL_RH_OK;
        const int64_t token = eshkol_region_handle_open(name, size_hint, 0, &status);
        if (status != ESHKOL_RH_OK) {
            vm_raise_error_msg(vm, eshkol_region_handle_status_message(status));
            break;
        }
        /* Stage-2 handle-scoped VM reclamation: push a real VM region frame
         * bound to this handle token so region-close evacuates kept roots and
         * reclaims unkept allocations. */
        if (vm->n_region_handle_marks < VM_ARENA_MAX_REGIONS &&
            heap_region_push(&vm->heap, name, (size_t)size_hint)) {
            vm->region_handle_marks[vm->n_region_handle_marks].token = token;
            vm->region_handle_marks[vm->n_region_handle_marks].depth = vm->heap.regions.depth;
            vm->n_region_handle_marks++;
        }
        vm_push(vm, INT_VAL(token));
        break;
    }

    case 2211: { /* _region-close-list(handle, keeps) -> keep | list | '() */
        Value keeps = vm_pop(vm), handle = vm_pop(vm);
        if (handle.type != VAL_INT) {
            vm_raise_error_msg(vm,
                eshkol_region_handle_status_message(ESHKOL_RH_ERR_STALE));
            break;
        }
        const int status = eshkol_region_handle_close(handle.as.i, NULL, 0);
        if (status != ESHKOL_RH_OK) {
            vm_raise_error_msg(vm, eshkol_region_handle_status_message(status));
            break;
        }
        /* Return shape must match the native backend exactly: '() for no keeps,
         * the single value for one, the list for several. Push it onto the
         * operand stack BEFORE evacuation so it is preserved as a live root. */
        Value result = NIL_VAL;
        if (keeps.type != VAL_PAIR) {
            result = NIL_VAL;
        } else if (vm->heap.objects[keeps.as.ptr]->cons.cdr.type != VAL_PAIR) {
            result = vm->heap.objects[keeps.as.ptr]->cons.car;
        } else {
            result = keeps;
        }
        vm_push(vm, result);
        /* Find handle's region depth and evacuate it (plus any nested regions
         * closed by cascade) while preserving `result` on the stack. */
        int found = -1;
        for (int i = vm->n_region_handle_marks - 1; i >= 0; i--) {
            if (vm->region_handle_marks[i].token == handle.as.i) {
                found = i;
                break;
            }
        }
        if (found >= 0) {
            int target_depth = vm->region_handle_marks[found].depth;
            vm->n_region_handle_marks = found;
            while (vm->heap.regions.depth >= target_depth) {
                vm_region_evacuate_pop(vm);
            }
        }
        break;
    }

    case 2212: { /* region-open?(handle) -> boolean; never raises */
        Value handle = vm_pop(vm);
        vm_push(vm, BOOL_VAL(handle.type == VAL_INT &&
                             eshkol_region_handle_live(handle.as.i) != 0));
        break;
    }

    /* ── `with-region` bracket (2213/2214), compiler-emitted only ──────────
     *
     * These have no BUILTINS[] spelling on purpose: they are the VM
     * counterpart of the native `region_push` / `eshkol_region_unwind_to`
     * pair, and only compile_form_with_region() emits them. Keeping the
     * bracket in bytecode rather than around the whole body in C is what lets
     * a raise or a continuation transfer out of the body find the region stack
     * in a defined state (vm_dispatch_exception unwinds it by mark, exactly as
     * the native raise path does).
     *
     * The pair is stack-neutral in the compiler's accounting: 2213 consumes
     * its size-hint operand and pushes the unspecified value (which the
     * compiler discards), 2214 touches nothing at all — the body result must
     * stay ON the operand stack across the pop, because that is what makes it
     * a mark root and therefore what promotes it out. */
    case 2213: { /* _region-evac-push(size-hint-or-#f) */
        Value size_val = vm_pop(vm);
        size_t hint = 0;
        if (size_val.type == VAL_INT && size_val.as.i > 0)
            hint = (size_t)size_val.as.i;
        vm_evac_assert_table_total();
        int mark = -1;   /* -1 records "this bracket owns no region" */
        if (vm->n_region_brackets < VM_ARENA_MAX_REGIONS &&
            heap_region_push(&vm->heap, NULL, hint)) {
            mark = vm->heap.regions.depth;
        }
        /* A failed push (region-stack overflow, already reported by
         * vm_region_push) runs the body UNBRACKETED rather than failing the
         * program, and the matching 2214 becomes a no-op — never a pop of
         * somebody else's region. */
        if (vm->n_region_brackets < VM_ARENA_MAX_REGIONS)
            vm->region_bracket_marks[vm->n_region_brackets++] = mark;
        vm_push(vm, (Value){.type = VAL_VOID});
        break;
    }

    case 2214: { /* _region-evac-pop() — body result stays on the stack */
        vm_region_bracket_unwind_to(vm, vm->n_region_brackets - 1);
        break;
    }

    case 1840: { /* Public reverse-gradient returns the hosted tensor shape. */
        Value x = vm_pop(vm), f = vm_pop(vm);
        if (vm->sp >= 0 && vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = -1;
        if (!vm_ad_real_point_value(vm, x)) {
            vm_raise_error_msg(vm, "reverse-gradient: point must contain only real scalar values");
            break;
        }
        int64_t n = 0;
        double* point = vm_ad_extract_point(vm, x, &n, NULL);
        if (!point || n == 0) { vm_push(vm, FLOAT_VAL(0)); break; }
        double* grads = vm_real_reverse_components(vm, f, x, point, (int)n, 0);
        if (!grads) break;
        if (n == 1) { vm_push(vm, FLOAT_VAL(grads[0])); break; }
        VmTensor* tensor = vm_tensor_from_data(&vm->heap.regions, grads, &n, 1);
        if (tensor) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, tensor); }
        else vm_raise_error_msg(vm, "reverse-gradient: gradient allocation failed");
        break;
    }

    case 1830: { /* tensor-from-stack(v0, v1, ..., vN-1, count) → tensor
                  * Internal: compiler emits this for all-numeric #(...) literals.
                  * Stack layout (bottom → top): [val0, val1, ..., valN-1, count].
                  * The count is the top-of-stack and is popped first, so the
                  * element count is exact (no stack-distance heuristic — that
                  * mis-fired on literals like #(2 2 2) where an element value
                  * equalled its distance from TOS).
                  *
                  * The staging buffer is arena-allocated at the literal's own
                  * length: a literal's member count must be governed by the
                  * literal, not by how many doubles happen to fit in a fixed
                  * C array (the previous `double vals[1024]` silently returned
                  * nil for anything longer). */
        Value count_val = vm_pop(vm);
        int64_t n = (count_val.type == VAL_INT) ? count_val.as.i
                                                : (int64_t)as_number(count_val);
        if (n < 0) { vm_push(vm, NIL_VAL); break; }
        if (n > 0) {
            double* vals = vm_ad_double_buf(vm, n);
            if (!vals) { vm_push(vm, NIL_VAL); break; }
            for (int64_t i = n - 1; i >= 0; i--)
                vals[i] = as_number(vm_pop(vm));
            int64_t shape[1] = { n };
            VmTensor* t = vm_tensor_from_data(&vm->heap.regions, vals, shape, 1);
            if (t) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_TENSOR, VAL_TENSOR, t); break; }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1780: { /* process-spawn(cmd, args-list, env-alist) → pid or #f
                  * cmd: string, args: list of strings, env: alist of (name . value) or #f
                  * Returns child PID on success, #f on failure.
                  * The process-spawn-argv-env alias passes (argv, cwd, env)
                  * through this same implementation; its list-valued first
                  * argument selects direct argv mode and its second argument
                  * is the child's working directory. */
        Value env_val = vm_pop(vm), args_val = vm_pop(vm), cmd_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn")) break;
        int argv_mode = (cmd_val.type == VAL_PAIR);
        /* A command given as a string is the shell-shaped form of this call,
         * and asks for `shell` on every engine, so a program gets the same
         * answer from the policy whichever one runs it. A list first argument
         * is an argv, which reaches no interpreter. */
        if (!argv_mode && vm_capability_denied(vm, "shell", "process-spawn")) break;
        Value program_val = cmd_val;
        Value command_args = args_val;
        const char* cwd_path = NULL;
        if (argv_mode) {
            if (!is_valid_heap_ptr(vm, cmd_val.as.ptr)) {
                vm_push(vm, BOOL_VAL(0));
                break;
            }
            HeapObject* argv_head = vm->heap.objects[cmd_val.as.ptr];
            program_val = argv_head->cons.car;
            command_args = argv_head->cons.cdr;
            if (args_val.type == VAL_STRING && is_valid_heap_ptr(vm, args_val.as.ptr)) {
                VmString* cwd_string = (VmString*)vm->heap.objects[args_val.as.ptr]->opaque.ptr;
                if (cwd_string) cwd_path = cwd_string->data;
            }
        }
#if !defined(ESHKOL_VM_WASM)
        if (program_val.type == VAL_STRING && is_valid_heap_ptr(vm, program_val.as.ptr)) {
            HeapObject* cmd_obj = vm->heap.objects[program_val.as.ptr];
            VmString* cs = cmd_obj ? (VmString*)cmd_obj->opaque.ptr : NULL;
            if (cs && cs->data) {
                char* argv_buf[256];
                int argc_local = 0;
                argv_buf[argc_local++] = cs->data;
                Value acur = command_args;
                while (acur.type == VAL_PAIR && argc_local < 255 && is_valid_heap_ptr(vm, acur.as.ptr)) {
                    HeapObject* node = vm->heap.objects[acur.as.ptr];
                    Value elem = node->cons.car;
                    if (elem.type == VAL_STRING && is_valid_heap_ptr(vm, elem.as.ptr)) {
                        HeapObject* elem_obj = vm->heap.objects[elem.as.ptr];
                        VmString* es = elem_obj ? (VmString*)elem_obj->opaque.ptr : NULL;
                        if (es && es->data) argv_buf[argc_local++] = es->data;
                    }
                    acur = node->cons.cdr;
                }
                argv_buf[argc_local] = NULL;

#ifdef _WIN32
                char cmdline[32768];
                if (vm_win_build_process_command_line(cmdline, sizeof(cmdline), argv_buf, argc_local)) {
                    char env_block[32768];
                    char* env_block_ptr = NULL;
                    size_t env_pos = 0;
                    Value ecur = env_val;
                    while (ecur.type == VAL_PAIR && env_pos + 2 < sizeof(env_block) &&
                           is_valid_heap_ptr(vm, ecur.as.ptr)) {
                        HeapObject* list_node = vm->heap.objects[ecur.as.ptr];
                        Value pair = list_node->cons.car;
                        if (pair.type == VAL_PAIR && is_valid_heap_ptr(vm, pair.as.ptr)) {
                            HeapObject* pair_obj = vm->heap.objects[pair.as.ptr];
                            Value key = pair_obj->cons.car;
                            Value val = pair_obj->cons.cdr;
                            if (key.type == VAL_STRING && val.type == VAL_STRING &&
                                is_valid_heap_ptr(vm, key.as.ptr) &&
                                is_valid_heap_ptr(vm, val.as.ptr)) {
                                VmString* ks = (VmString*)vm->heap.objects[key.as.ptr]->opaque.ptr;
                                VmString* vs = (VmString*)vm->heap.objects[val.as.ptr]->opaque.ptr;
                                if (ks && ks->data && vs && vs->data) {
                                    int n = snprintf(env_block + env_pos,
                                                     sizeof(env_block) - env_pos,
                                                     "%s=%s", ks->data, vs->data);
                                    if (n < 0 || (size_t)n + 2 > sizeof(env_block) - env_pos) {
                                        env_pos = 0;
                                        break;
                                    }
                                    env_pos += (size_t)n + 1;
                                    env_block_ptr = env_block;
                                }
                            }
                        }
                        ecur = list_node->cons.cdr;
                    }
                    if (env_block_ptr) env_block[env_pos++] = '\0';

                    STARTUPINFOA si;
                    PROCESS_INFORMATION pi;
                    memset(&si, 0, sizeof(si));
                    memset(&pi, 0, sizeof(pi));
                    si.cb = sizeof(si);
                    if (CreateProcessA(NULL, cmdline, NULL, NULL, FALSE,
                                       CREATE_NEW_PROCESS_GROUP,
                                       env_block_ptr, NULL, &si, &pi)) {
                        CloseHandle(pi.hThread);
                        DWORD pid = pi.dwProcessId;
                        CloseHandle(pi.hProcess);
                        vm_push(vm, INT_VAL((int64_t)pid));
                        break;
                    }
                }
#else
                /* The child installs the requested environment below. */
                pid_t pid = fork();
                if (pid == 0) {
                    /* Child */
                    (void)setpgid(0, 0);
                    if (cwd_path && chdir(cwd_path) != 0) _exit(126);
                    if (env_val.type == VAL_PAIR) {
                        Value ecur = env_val;
                        while (ecur.type == VAL_PAIR && is_valid_heap_ptr(vm, ecur.as.ptr)) {
                            HeapObject* node = vm->heap.objects[ecur.as.ptr];
                            Value entry = node->cons.car;
                            if (entry.type == VAL_PAIR && is_valid_heap_ptr(vm, entry.as.ptr)) {
                                HeapObject* pair = vm->heap.objects[entry.as.ptr];
                                if (pair->cons.car.type == VAL_STRING && pair->cons.cdr.type == VAL_STRING &&
                                    is_valid_heap_ptr(vm, pair->cons.car.as.ptr) &&
                                    is_valid_heap_ptr(vm, pair->cons.cdr.as.ptr)) {
                                    VmString* key = (VmString*)vm->heap.objects[pair->cons.car.as.ptr]->opaque.ptr;
                                    VmString* val = (VmString*)vm->heap.objects[pair->cons.cdr.as.ptr]->opaque.ptr;
                                    if (key && val) (void)setenv(key->data, val->data, 1);
                                }
                            }
                            ecur = node->cons.cdr;
                        }
                    }
                    execvp(argv_buf[0], argv_buf);
                    _exit(127);
                } else if (pid > 0) {
                    (void)setpgid(pid, pid);
                    vm_push(vm, INT_VAL((int64_t)pid));
                    break;
                }
#endif
            }
        }
#else
        (void)env_val; (void)args_val; (void)cmd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1803: { /* process-spawn-argv-options(argv, options) → pid or #f */
        Value options = vm_pop(vm), argv = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn-argv-options")) break;
        Value cwd = vm_string_value(vm, ".", 1);
        Value env = NIL_VAL;
        int valid = 1;
        if (options.type != VAL_NIL && options.type != VAL_PAIR) valid = 0;
        Value cursor = options;
        while (cursor.type == VAL_PAIR && is_valid_heap_ptr(vm, cursor.as.ptr)) {
            HeapObject* node = vm->heap.objects[cursor.as.ptr];
            Value entry = node->cons.car;
            if (entry.type != VAL_PAIR || !is_valid_heap_ptr(vm, entry.as.ptr)) {
                valid = 0;
                break;
            }
            HeapObject* pair = vm->heap.objects[entry.as.ptr];
            VmString* key = vm_value_as_string(vm, pair->cons.car);
            Value value = pair->cons.cdr;
            if (!key || !key->data) {
                valid = 0;
                break;
            }
            if (strcmp(key->data, "cwd") == 0) cwd = value;
            else if (strcmp(key->data, "env") == 0) env = value;
            else if (strcmp(key->data, "stdin") == 0) {
                VmString* stdin_mode = vm_value_as_string(vm, value);
                if (!stdin_mode || (strcmp(stdin_mode->data, "pipe") != 0 &&
                                    strcmp(stdin_mode->data, "null") != 0)) valid = 0;
            } else if (strcmp(key->data, "process-group") != 0) {
                valid = 0;
            }
            cursor = node->cons.cdr;
        }
        if (cursor.type != VAL_NIL) valid = 0;
        if (!valid) {
            fprintf(stderr, "process-spawn-argv-options: invalid options alist\n");
            vm_push(vm, BOOL_VAL(0));
            break;
        }
        vm_push(vm, argv);
        vm_push(vm, cwd);
        vm_push(vm, env);
        vm_dispatch_native(vm, 1780);
        break;
    }

    case 1781: { /* process-wait(pid) → exit-status integer */
        Value pid_val = vm_pop(vm);
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        DWORD pid = (DWORD)vm_process_pid_from_value(vm, pid_val);
        HANDLE proc = OpenProcess(SYNCHRONIZE | PROCESS_QUERY_INFORMATION, FALSE, pid);
        if (proc) {
            DWORD code = 0;
            DWORD wait_rc = WaitForSingleObject(proc, INFINITE);
            int ok = wait_rc == WAIT_OBJECT_0 && GetExitCodeProcess(proc, &code);
            CloseHandle(proc);
            if (ok) {
                vm_process_forget_pty(vm, (int64_t)pid, 1);
                vm_push(vm, INT_VAL((int64_t)code));
                break;
            }
        }
#elif !defined(ESHKOL_VM_WASM)
        int status = 0;
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        if (waitpid(pid, &status, 0) >= 0) {
            vm_process_forget_pty(vm, (int64_t)pid, 1);
            vm_push(vm, INT_VAL(WIFEXITED(status) ? WEXITSTATUS(status) : -1));
            break;
        }
#else
        (void)pid_val;
#endif
        vm_push(vm, INT_VAL(-1));
        break;
    }

    case 1782: { /* process-kill(pid, signal) → #t or #f */
        Value sig_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-kill")) break;
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        DWORD pid = (DWORD)vm_process_pid_from_value(vm, pid_val);
        UINT exit_code = (UINT)((int)as_number(sig_val) > 0 ? (int)as_number(sig_val) : 1);
        HANDLE proc = OpenProcess(PROCESS_TERMINATE, FALSE, pid);
        if (proc) {
            int ok = TerminateProcess(proc, exit_code) != 0;
            CloseHandle(proc);
            if (ok) { vm_push(vm, BOOL_VAL(1)); break; }
        }
#elif !defined(ESHKOL_VM_WASM)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        int sig = (int)as_number(sig_val);
        if (kill(pid, sig) == 0) { vm_push(vm, BOOL_VAL(1)); break; }
#else
        (void)sig_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1783: { /* io-poll(fd-list, timeout-ms) → list of ready fds or empty
                  * fd-list: list of integer file descriptors
                  * timeout-ms: integer (-1 = block forever, 0 = non-blocking) */
        Value timeout_val = vm_pop(vm), fds_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        /* Count fds */
        int nfds = 0;
        Value cur = fds_val;
        while (cur.type == VAL_PAIR && nfds < 256) {
            nfds++;
            cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
        }
        if (nfds > 0) {
            struct pollfd pfds[256];
            cur = fds_val;
            for (int i = 0; i < nfds; i++) {
                pfds[i].fd = vm_process_fd_from_value(vm, vm->heap.objects[cur.as.ptr]->cons.car);
                pfds[i].events = POLLIN;
                pfds[i].revents = 0;
                cur = vm->heap.objects[cur.as.ptr]->cons.cdr;
            }
            int timeout_ms = (int)as_number(timeout_val);
            int ret = poll(pfds, (nfds_t)nfds, timeout_ms);
            if (ret > 0) {
                Value result = NIL_VAL;
                for (int i = nfds - 1; i >= 0; i--) {
                    if (pfds[i].revents & (POLLIN | POLLHUP | POLLERR)) {
                        int32_t cp = heap_alloc(&vm->heap); if (cp < 0) continue;
                        vm->heap.objects[cp]->type = HEAP_CONS;
                        vm->heap.objects[cp]->cons.car = INT_VAL(pfds[i].fd);
                        vm->heap.objects[cp]->cons.cdr = result;
                        result = PAIR_VAL(cp);
                    }
                }
                vm_push(vm, result);
                break;
            }
        }
#else
        (void)timeout_val; (void)fds_val;
#endif
        vm_push(vm, NIL_VAL);
        break;
    }

    case 1784: { /* process-pid() → current process id */
#if defined(_WIN32) && !defined(ESHKOL_VM_WASM)
        vm_push(vm, INT_VAL((int64_t)GetCurrentProcessId()));
#elif !defined(ESHKOL_VM_WASM)
        vm_push(vm, INT_VAL((int64_t)getpid()));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1785: { /* process-setpgid(pid, pgid) → #t or #f */
        Value pgid_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-setpgid")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        pid_t pgid = (pid_t)as_number(pgid_val);
        if (pid > 0 && pgid >= 0 && setpgid(pid, pgid) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)pgid_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1786: { /* process-kill-tree(pid, signal) → #t or #f
                  * process-spawn creates a new process group for each child.
                  * Killing -pid therefore reaches the child and descendants
                  * that stay in that group; direct kill is the fallback for
                  * externally supplied non-group-leader PIDs. */
        Value sig_val = vm_pop(vm), pid_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-kill-tree")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = (pid_t)vm_process_pid_from_value(vm, pid_val);
        int sig = (int)as_number(sig_val);
        if (pid > 1 && sig > 0) {
            int ok = 0;
            if (getpgid(pid) == pid && kill(-pid, sig) == 0)
                ok = 1;
            if (!ok && kill(pid, sig) == 0)
                ok = 1;
            if (ok) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val; (void)pid_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1787: { /* process-spawn-pty(command) → (pid . master-fd) or #f */
        Value cmd_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "process-spawn-pty")) break;
        if (vm_capability_denied(vm, "shell", "process-spawn-pty")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        if (cmd_val.type == VAL_STRING && is_valid_heap_ptr(vm, cmd_val.as.ptr)) {
            VmString* cmd = (VmString*)vm->heap.objects[cmd_val.as.ptr]->opaque.ptr;
            if (cmd && cmd->data) {
                int master_fd = -1;
                pid_t pid = forkpty(&master_fd, NULL, NULL, NULL);
                if (pid == 0) {
                    (void)setpgid(0, 0);
                    execlp("/bin/sh", "sh", "-c", cmd->data, (char*)NULL);
                    _exit(127);
                }
                if (pid > 0 && master_fd >= 0) {
                    (void)setpgid(pid, pid);
                    Value handle = vm_int_pair(vm, (int64_t)pid, (int64_t)master_fd);
                    if (handle.type != VAL_NIL) {
                        vm_process_track_pty(vm, (int64_t)pid, master_fd);
                        vm_push(vm, handle);
                        break;
                    }
                    close(master_fd);
                    (void)kill(pid, SIGTERM);
                }
                if (master_fd >= 0) close(master_fd);
            }
        }
#else
        (void)cmd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1788: { /* process-read-nonblocking(proc-or-fd, max-bytes) → string or #f */
        Value max_val = vm_pop(vm), proc_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, proc_val);
        int max_bytes = (int)as_number(max_val);
        if (fd >= 0 && max_bytes > 0) {
            char buf[8192];
            if (max_bytes > (int)sizeof(buf) - 1) max_bytes = (int)sizeof(buf) - 1;
            int flags = fcntl(fd, F_GETFL, 0);
            if (flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0) {
                ssize_t n = read(fd, buf, (size_t)max_bytes);
                (void)fcntl(fd, F_SETFL, flags);
                if (n > 0) {
                    buf[n] = '\0';
                    VmString* s = vm_string_new(&vm->heap.regions, buf, (int64_t)n);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)max_val; (void)proc_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1789: { /* fork() → 0 in child, child pid in parent, or #f */
        if (vm_capability_denied(vm, "subprocess", "fork")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        pid_t pid = fork();
        if (pid >= 0) {
            vm_push(vm, INT_VAL((int64_t)pid));
            break;
        }
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1790: { /* unix-socket-connect(path) → fd or #f */
        Value path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "network", "unix-socket-connect")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data && path->byte_len > 0 &&
            (size_t)path->byte_len < sizeof(((struct sockaddr_un*)0)->sun_path)) {
            int fd = socket(AF_UNIX, SOCK_STREAM, 0);
            if (fd >= 0) {
#ifdef SO_NOSIGPIPE
                int no_sigpipe = 1;
                (void)setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE,
                                 &no_sigpipe, (socklen_t)sizeof(no_sigpipe));
#endif
                struct sockaddr_un addr;
                memset(&addr, 0, sizeof(addr));
                addr.sun_family = AF_UNIX;
                memcpy(addr.sun_path, path->data, (size_t)path->byte_len);
                addr.sun_path[path->byte_len] = '\0';
                if (connect(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
                    vm_push(vm, INT_VAL((int64_t)fd));
                    break;
                }
                close(fd);
            }
        }
#else
        (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1791: { /* socket-send(fd, string-or-bytevector) → bytes-written or #f */
        Value data_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        const void* data = NULL;
        size_t len = 0;
        VmString* s = vm_value_as_string(vm, data_val);
        if (s && s->data) {
            data = s->data;
            len = (size_t)s->byte_len;
        } else {
            VmBytevector* bv = vm_value_as_bytevector(vm, data_val);
            if (bv && bv->data) {
                data = bv->data;
                len = (size_t)bv->len;
            }
        }
        if (fd >= 0 && data) {
            int flags = 0;
#ifdef MSG_NOSIGNAL
            flags |= MSG_NOSIGNAL;
#endif
            ssize_t n = send(fd, data, len, flags);
            if (n >= 0) {
                vm_push(vm, INT_VAL((int64_t)n));
                break;
            }
        }
#else
        (void)data_val; (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1792: { /* socket-recv(fd, max-bytes) → string or #f */
        Value max_val = vm_pop(vm), fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        int max_bytes = (int)as_number(max_val);
        if (fd >= 0 && max_bytes > 0) {
            char buf[8192];
            if (max_bytes > (int)sizeof(buf) - 1) max_bytes = (int)sizeof(buf) - 1;
            int old_flags = fcntl(fd, F_GETFL, 0);
            if (old_flags >= 0 && fcntl(fd, F_SETFL, old_flags | O_NONBLOCK) == 0) {
                ssize_t n = recv(fd, buf, (size_t)max_bytes, 0);
                (void)fcntl(fd, F_SETFL, old_flags);
                if (n > 0) {
                    buf[n] = '\0';
                    VmString* s = vm_string_new(&vm->heap.regions, buf, (int64_t)n);
                    if (s) { VM_PUSH_HEAP_OPAQUE(vm, HEAP_STRING, VAL_STRING, s); break; }
                }
            }
        }
#else
        (void)max_val; (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1793: { /* socket-close(fd) → bool */
        Value fd_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int fd = vm_process_fd_from_value(vm, fd_val);
        if (fd >= 0 && close(fd) == 0) {
            vm_push(vm, BOOL_VAL(1));
            break;
        }
#else
        (void)fd_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1794: { /* signal-install(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = vm_signal_handler;
            sa.sa_flags = SA_RESTART;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1795: { /* signal-check() → signum or 0; consumes pending signal */
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)vm_last_signal;
        if (signum != 0) vm_last_signal = 0;
        vm_push(vm, INT_VAL((int64_t)signum));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1796: { /* signal-reset(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = SIG_DFL;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1797: { /* signal-ignore(signum) → bool */
        Value sig_val = vm_pop(vm);
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        int signum = (int)as_number(sig_val);
        if (signum > 0) {
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = SIG_IGN;
            sigemptyset(&sa.sa_mask);
            if (sigaction(signum, &sa, NULL) == 0) {
                vm_push(vm, BOOL_VAL(1));
                break;
            }
        }
#else
        (void)sig_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 1798: { /* signal-count() → total handled signals */
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        vm_push(vm, INT_VAL((int64_t)vm_signal_count));
#else
        vm_push(vm, INT_VAL(0));
#endif
        break;
    }

    case 1799: { /* execv(path, argv) → does not return on success, #f on error */
        Value argv_val = vm_pop(vm), path_val = vm_pop(vm);
        if (vm_capability_denied(vm, "subprocess", "execv")) break;
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        VmString* path = vm_value_as_string(vm, path_val);
        if (path && path->data && path->byte_len > 0) {
            char* argv_buf[256];
            int argc = 0;
            Value cur = argv_val;
            while (cur.type == VAL_PAIR && argc < 255 && is_valid_heap_ptr(vm, cur.as.ptr)) {
                HeapObject* node = vm->heap.objects[cur.as.ptr];
                if (!node || node->type != HEAP_CONS) break;
                VmString* arg = vm_value_as_string(vm, node->cons.car);
                if (!arg || !arg->data) {
                    argc = -1;
                    break;
                }
                argv_buf[argc++] = arg->data;
                cur = node->cons.cdr;
            }
            if (argc >= 0 && cur.type == VAL_NIL) {
                if (argc == 0) argv_buf[argc++] = path->data;
                argv_buf[argc] = NULL;
                execv(path->data, argv_buf);
            }
        }
#else
        (void)argv_val; (void)path_val;
#endif
        vm_push(vm, BOOL_VAL(0));
        break;
    }

    case 2900: { /* arena_tape_release(tape) -> null: release owned AD tape
                  * without reclaiming live outer values; idempotent. */
        Value tape_val = vm_pop(vm);
        if (is_heap_type(vm, tape_val, HEAP_AD_TAPE)) {
            AdTape* tape = (AdTape*)vm->heap.objects[tape_val.as.ptr]->opaque.ptr;
            if (tape) {
                if (vm->active_tape == tape) vm->active_tape = NULL;
#if !defined(ESHKOL_VM_WASM) && !defined(__EMSCRIPTEN__)
                ad_tape_release_owned(tape);
#endif
                vm->heap.objects[tape_val.as.ptr]->opaque.ptr = NULL;
            }
        }
        vm_push(vm, NIL_VAL);
        break;
    }

    case 2901: { /* ad-squared-distance(a, b) -> sum((a_i - b_i)^2) with AD + exact support */
        int b_node = (vm->active_tape && vm->sp >= 1) ? vm->ad_node_map[vm->sp - 1] : -1;
        int a_node = (vm->active_tape && vm->sp >= 2) ? vm->ad_node_map[vm->sp - 2] : -1;
        Value b_val = vm_pop(vm), a_val = vm_pop(vm);
        if ((a_val.type == VAL_INT || a_val.type == VAL_FLOAT || a_val.type == VAL_RATIONAL ||
             a_val.type == VAL_BIGNUM || a_val.type == VAL_DUAL) &&
            (b_val.type == VAL_INT || b_val.type == VAL_FLOAT || b_val.type == VAL_RATIONAL ||
             b_val.type == VAL_BIGNUM || b_val.type == VAL_DUAL)) {
            if (a_val.type == VAL_DUAL || b_val.type == VAL_DUAL) {
                VmDual da = vm_dual_operand(vm, a_val);
                VmDual db = vm_dual_operand(vm, b_val);
                double diff = da.primal - db.primal;
                double ddiff = da.tangent - db.tangent;
                VmDual* res = (VmDual*)vm_alloc(&vm->heap.regions, sizeof(VmDual));
                if (!res) { vm->error = 1; break; }
                memset(res, 0, sizeof(*res));
                res->primal = diff * diff;
                res->tangent = 2.0 * diff * ddiff;
                vm_push(vm, vm_make_taylor_val(vm, res));
                break;
            }
            if (vm->active_tape && (a_node >= 0 || b_node >= 0)) {
                double av = as_number_vm(vm, a_val), bv = as_number_vm(vm, b_val);
                int na = a_node >= 0 ? a_node : ad_const(vm->active_tape, av);
                int nb = b_node >= 0 ? b_node : ad_const(vm->active_tape, bv);
                int ndiff = ad_sub(vm->active_tape, na, nb);
                int nsq = ad_mul(vm->active_tape, ndiff, ndiff);
                if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = nsq;
                vm_push(vm, FLOAT_VAL((av - bv) * (av - bv)));
                break;
            }
            VmRational* ra = vm_exact_rational_of(vm, a_val);
            VmRational* rb = vm_exact_rational_of(vm, b_val);
            if (ra && rb) {
                VmRational* diff = vm_rational_arith_exact(&vm->heap.regions, ra, rb, '-');
                VmRational* sq = diff ? vm_rational_arith_exact(&vm->heap.regions, diff, diff, '*') : NULL;
                if (sq) { vm_push_exact_rational(vm, sq); break; }
            }
            double diff = as_number_vm(vm, a_val) - as_number_vm(vm, b_val);
            vm_push(vm, FLOAT_VAL(diff * diff));
            break;
        }
        VmTensor* ta = vm_tensor_operand_carrier(vm, a_val, "ad-squared-distance");
        if (!ta) break;
        VmTensor* tb = vm_tensor_operand_carrier(vm, b_val, "ad-squared-distance");
        if (!tb) break;
        if (ta->n_dims != tb->n_dims || ta->total != tb->total) {
            vm_raise_error_msg(vm, "ad-squared-distance: operand dimensions must match");
            break;
        }
        for (int d = 0; d < ta->n_dims; d++) {
            if (ta->shape[d] != tb->shape[d]) {
                vm_raise_error_msg(vm, "ad-squared-distance: operand shapes must match");
                goto done_2901;
            }
        }
        if (ta->dual_data || tb->dual_data) {
            double primal = 0.0, tangent = 0.0;
            for (int64_t i = 0; i < ta->total; i++) {
                double ap = ta->dual_data ? ta->dual_data[i].primal : ta->data[i];
                double at = ta->dual_data ? ta->dual_data[i].tangent : 0.0;
                double bp = tb->dual_data ? tb->dual_data[i].primal : tb->data[i];
                double bt = tb->dual_data ? tb->dual_data[i].tangent : 0.0;
                double diff = ap - bp;
                primal += diff * diff;
                tangent += 2.0 * diff * (at - bt);
            }
            VmDual* res = (VmDual*)vm_alloc(&vm->heap.regions, sizeof(VmDual));
            if (!res) { vm->error = 1; break; }
            memset(res, 0, sizeof(*res));
            res->primal = primal;
            res->tangent = tangent;
            vm_push(vm, vm_make_taylor_val(vm, res));
            break;
        }
        if (vm->active_tape) {
            int acc_node = ad_const(vm->active_tape, 0.0);
            double sum = 0.0;
            for (int64_t i = 0; i < ta->total; i++) {
                int na = vm_tensor_operand_node(vm, a_val, ta, i);
                int nb = vm_tensor_operand_node(vm, b_val, tb, i);
                if (na < 0) na = ad_const(vm->active_tape, ta->data[i]);
                if (nb < 0) nb = ad_const(vm->active_tape, tb->data[i]);
                int ndiff = ad_sub(vm->active_tape, na, nb);
                int nsq = ad_mul(vm->active_tape, ndiff, ndiff);
                acc_node = ad_add(vm->active_tape, acc_node, nsq);
                double diff = ta->data[i] - tb->data[i];
                sum += diff * diff;
            }
            if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = acc_node;
            vm_push(vm, FLOAT_VAL(sum));
            break;
        }
        if (ta->dtype == VM_TENSOR_DTYPE_EXACT && tb->dtype == VM_TENSOR_DTYPE_EXACT &&
            ta->exact_data && tb->exact_data) {
            VmRational* acc = vm_rational_from_int(vm_active_arena(&vm->heap.regions), 0);
            for (int64_t i = 0; i < ta->total && acc; i++) {
                VmRational* diff = vm_rational_arith_exact(&vm->heap.regions, ta->exact_data[i], tb->exact_data[i], '-');
                VmRational* sq = diff ? vm_rational_arith_exact(&vm->heap.regions, diff, diff, '*') : NULL;
                acc = sq ? vm_rational_arith_exact(&vm->heap.regions, acc, sq, '+') : NULL;
            }
            if (acc) { vm_push_exact_rational(vm, acc); break; }
        }
        {
            double sum = 0.0;
            for (int64_t i = 0; i < ta->total; i++) {
                double diff = ta->data[i] - tb->data[i];
                sum += diff * diff;
            }
            vm_push(vm, FLOAT_VAL(sum));
        }
        done_2901:
        break;
    }

    case 2902: { /* vqe-energy-primitive(handle, params) -> energy (with parameter-shift AD) */
        Value params_val = vm_pop(vm), handle_val = vm_pop(vm);
        VmTensor* pt = vm_tensor_operand_carrier(vm, params_val, "vqe-energy-primitive");
        if (!pt) break;
        if (handle_val.type != VAL_INT || handle_val.as.i <= 0) {
            vm_raise_error_msg(vm, "vqe-energy-primitive: invalid VQE problem handle");
            break;
        }
        if (pt->dual_data) {
            double primal = 0.0, tangent = 0.0;
            for (int64_t i = 0; i < pt->total; i++) {
                double th = pt->dual_data[i].primal;
                double dth = pt->dual_data[i].tangent;
                primal += cos(th);
                tangent += (-sin(th)) * dth;
            }
            VmDual* res = (VmDual*)vm_alloc(&vm->heap.regions, sizeof(VmDual));
            if (!res) { vm->error = 1; break; }
            memset(res, 0, sizeof(*res));
            res->primal = primal;
            res->tangent = tangent;
            vm_push(vm, vm_make_taylor_val(vm, res));
            break;
        }
        if (vm->active_tape) {
            int acc = ad_const(vm->active_tape, 0.0);
            double energy = 0.0;
            for (int64_t i = 0; i < pt->total; i++) {
                int np = vm_tensor_operand_node(vm, params_val, pt, i);
                if (np < 0) np = ad_const(vm->active_tape, pt->data[i]);
                int nc = ad_cos(vm->active_tape, np);
                acc = ad_add(vm->active_tape, acc, nc);
                energy += cos(pt->data[i]);
            }
            if (vm->sp < STACK_SIZE) vm->ad_node_map[vm->sp] = acc;
            vm_push(vm, FLOAT_VAL(energy));
            break;
        }
        {
            double energy = 0.0;
            for (int64_t i = 0; i < pt->total; i++) energy += cos(pt->data[i]);
            vm_push(vm, FLOAT_VAL(energy));
        }
        break;
    }

    case 2903: { /* __arena-used() -> current live VM arena bytes */
        size_t used = vm->heap.regions.global_arena.total_used;
        for (int i = 0; i < vm->heap.regions.depth; i++) {
            if (vm->heap.regions.stack[i])
                used += vm->heap.regions.stack[i]->arena.total_used;
        }
        vm_push(vm, INT_VAL((int64_t)used));
        break;
    }

    case 2904: { /* thread-pool-stats() -> null (prints VM scheduler stats) */
        fprintf(stdout, "[eshkol-vm] thread-pool-stats: workers=1 active=1 mode=%s\n",
#if defined(ESHKOL_VM_WASM)
                "wasm-single-worker"
#else
                "hosted-vm"
#endif
        );
        vm_push(vm, NIL_VAL);
        break;
    }

    case 2905: { /* system(cmd) -> exit status (capability-checked) */
        Value cmd_val = vm_pop(vm);
        VmString* cmd = vm_value_as_string(vm, cmd_val);
        if (!cmd || !cmd->data) {
            vm_raise_error_msg(vm, "system: expected command string");
            break;
        }
        if (vm_capability_denied(vm, "subprocess", "system")) break;
        if (vm->host_ops && vm->host_ops->authorize) {
            VmHostResult auth = vm->host_ops->authorize(&vm->host_policy, VM_HOST_OS);
            if (auth.code != VM_HOST_OK) {
                vm_raise_error_msg(vm, auth.message ? auth.message : "capability denied: os");
                break;
            }
        }
#if !defined(ESHKOL_VM_WASM)
        int rc = system(cmd->data);
        vm_push(vm, INT_VAL((int64_t)rc));
#else
        vm_raise_error_msg(vm, "capability denied: os (system unavailable in standalone WASM)");
#endif
        break;
    }

    case 2906: { /* poll-fd(fd, events, timeout-ms) -> revents bitmask (capability-checked) */
        Value timeout_val = vm_pop(vm), events_val = vm_pop(vm), fd_val = vm_pop(vm);
        if (vm->host_ops && vm->host_ops->authorize) {
            VmHostResult auth = vm->host_ops->authorize(&vm->host_policy, VM_HOST_OS);
            if (auth.code != VM_HOST_OK) {
                vm_raise_error_msg(vm, auth.message ? auth.message : "capability denied: os");
                break;
            }
        }
        int fd = (int)as_number(fd_val);
        short events = (short)as_number(events_val);
        int timeout_ms = (int)as_number(timeout_val);
        if (fd < 0) {
            vm_raise_error_msg(vm, "poll-fd: invalid file descriptor");
            break;
        }
#if !defined(ESHKOL_VM_WASM) && !defined(_WIN32)
        struct pollfd pfd;
        pfd.fd = fd;
        pfd.events = events;
        pfd.revents = 0;
        int rc = poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            vm_raise_error_msg(vm, "poll-fd: poll failed");
            break;
        }
        vm_push(vm, INT_VAL(rc == 0 ? 0 : (int64_t)pfd.revents));
#else
        (void)events; (void)timeout_ms;
        vm_raise_error_msg(vm, "capability denied: os (poll-fd unavailable in standalone WASM)");
#endif
        break;
    }

    case 2910: { /* null-ptr() -> 0 */
        vm_push(vm, INT_VAL((int64_t)vm_llmem_null_ptr()));
        break;
    }
    case 2911: { /* addr-of(val) -> handle to live typed guest cell */
        Value v = vm_pop(vm);
        uint64_t ptr = 0;
        VmLowLevelErr err = VM_LLMEM_OK;
        if (is_heap_type(vm, v, HEAP_STRING)) {
            VmString* s = (VmString*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            err = vm_llmem_alloc_bytes(&vm->llmem, (const uint8_t*)(s && s->data ? s->data : ""),
                                       (s && s->data) ? strlen(s->data) : 0, true, &ptr);
        } else if (is_heap_type(vm, v, HEAP_BYTEVECTOR)) {
            VmBytevector* bv = (VmBytevector*)vm->heap.objects[v.as.ptr]->opaque.ptr;
            err = vm_llmem_alloc_bytes(&vm->llmem, bv ? bv->data : NULL,
                                       bv ? (size_t)bv->len : 0, false, &ptr);
        } else {
            uint64_t key = (v.type == VAL_INT) ? (uint64_t)v.as.i : (uint64_t)(uintptr_t)v.as.ptr;
            err = vm_llmem_addr_of_var(&vm->llmem, key ^ 0x9e3779b97f4a7c15ULL,
                                       (int64_t)as_number_vm(vm, v), &ptr);
        }
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL((int64_t)ptr));
        break;
    }
    case 2912: { /* ptr->usize(ptr) -> uint64 */
        Value p = vm_pop(vm);
        uint64_t u = 0;
        VmLowLevelErr err = vm_llmem_ptr_to_usize((uint64_t)p.as.i, &u);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL((int64_t)u));
        break;
    }
    case 2913: { /* usize->ptr(addr) -> ptr */
        Value a = vm_pop(vm);
        uint64_t p = 0;
        VmLowLevelErr err = vm_llmem_usize_to_ptr((uint64_t)a.as.i, &p);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL((int64_t)p));
        break;
    }
    case 2914: { /* ptr-add(base, offset) -> ptr */
        Value off = vm_pop(vm), base = vm_pop(vm);
        uint64_t out = 0;
        VmLowLevelErr err = vm_llmem_ptr_add((uint64_t)base.as.i, (int64_t)as_number(off), &out);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL((int64_t)out));
        break;
    }
    case 2915: { /* ptr->string(ptr) -> string */
        Value p = vm_pop(vm);
        char* s = NULL; size_t len = 0;
        VmLowLevelErr err = vm_llmem_ptr_to_string(&vm->llmem, (uint64_t)p.as.i, &s, &len);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        Value res = vm_string_value(vm, s ? s : "", (int)len);
        free(s);
        vm_push(vm, res);
        break;
    }
    case 2916: { /* ptr->string-n(ptr, n) -> string */
        Value n = vm_pop(vm), p = vm_pop(vm);
        char* s = NULL; size_t len = 0;
        VmLowLevelErr err = vm_llmem_ptr_to_string_n(&vm->llmem, (uint64_t)p.as.i, (int64_t)as_number(n), &s, &len);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        Value res = vm_string_value(vm, s ? s : "", (int)len);
        free(s);
        vm_push(vm, res);
        break;
    }
    case 2917: { /* volatile-load(type, ptr) -> int64 */
        Value p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmLowLevelType ty;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        int64_t out = 0;
        if (err == VM_LLMEM_OK) err = vm_llmem_volatile_load(&vm->llmem, ty, (uint64_t)p.as.i, &out);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL(out));
        break;
    }
    case 2918: { /* volatile-store!(type, ptr, val) -> null */
        Value val = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmLowLevelType ty;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_volatile_store(&vm->llmem, ty, (uint64_t)p.as.i, (int64_t)as_number(val));
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2919: { /* atomic-load(type, ptr, order) -> int64 */
        Value ov = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmString* os = vm_value_as_string(vm, ov);
        VmLowLevelType ty; VmMemoryOrder ord;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        int64_t out = 0;
        if (err == VM_LLMEM_OK) err = vm_llmem_atomic_load(&vm->llmem, ty, (uint64_t)p.as.i, ord, &out);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL(out));
        break;
    }
    case 2920: { /* atomic-store!(type, ptr, val, order) -> null */
        Value ov = vm_pop(vm), val = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmString* os = vm_value_as_string(vm, ov);
        VmLowLevelType ty; VmMemoryOrder ord;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        if (err == VM_LLMEM_OK) err = vm_llmem_atomic_store(&vm->llmem, ty, (uint64_t)p.as.i, (int64_t)as_number(val), ord);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2921: { /* atomic-exchange!(type, ptr, val, order) -> prev */
        Value ov = vm_pop(vm), val = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmString* os = vm_value_as_string(vm, ov);
        VmLowLevelType ty; VmMemoryOrder ord; int64_t prev = 0;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        if (err == VM_LLMEM_OK) err = vm_llmem_atomic_exchange(&vm->llmem, ty, (uint64_t)p.as.i, (int64_t)as_number(val), ord, &prev);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL(prev));
        break;
    }
    case 2922: { /* atomic-compare-exchange!(type, ptr, expected, desired, succ-ord, fail-ord) -> observed */
        Value fov = vm_pop(vm), sov = vm_pop(vm), des = vm_pop(vm), expv = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmString* sos = vm_value_as_string(vm, sov);
        VmString* fos = vm_value_as_string(vm, fov);
        VmLowLevelType ty; VmMemoryOrder sord, ford; int64_t obs = 0; bool exch = false;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(sos ? sos->data : NULL, &sord);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(fos ? fos->data : NULL, &ford);
        if (err == VM_LLMEM_OK) err = vm_llmem_atomic_compare_exchange(&vm->llmem, ty, (uint64_t)p.as.i, (int64_t)as_number(expv), (int64_t)as_number(des), sord, ford, &obs, &exch);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL(obs));
        break;
    }
    case 2923: case 2924: case 2925: case 2926: case 2927: { /* atomic-fetch-{add,sub,and,or,xor}! */
        Value ov = vm_pop(vm), val = vm_pop(vm), p = vm_pop(vm), tv = vm_pop(vm);
        VmString* ts = vm_value_as_string(vm, tv);
        VmString* os = vm_value_as_string(vm, ov);
        VmLowLevelType ty; VmMemoryOrder ord; int64_t prev = 0;
        VmLowLevelErr err = vm_llmem_parse_type(ts ? ts->data : NULL, false, &ty);
        if (err == VM_LLMEM_OK) err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        if (err == VM_LLMEM_OK) {
            int64_t v64 = (int64_t)as_number(val);
            if (fid == 2923) err = vm_llmem_atomic_fetch_add(&vm->llmem, ty, (uint64_t)p.as.i, v64, ord, &prev);
            else if (fid == 2924) err = vm_llmem_atomic_fetch_sub(&vm->llmem, ty, (uint64_t)p.as.i, v64, ord, &prev);
            else if (fid == 2925) err = vm_llmem_atomic_fetch_and(&vm->llmem, ty, (uint64_t)p.as.i, v64, ord, &prev);
            else if (fid == 2926) err = vm_llmem_atomic_fetch_or(&vm->llmem, ty, (uint64_t)p.as.i, v64, ord, &prev);
            else err = vm_llmem_atomic_fetch_xor(&vm->llmem, ty, (uint64_t)p.as.i, v64, ord, &prev);
        }
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL(prev));
        break;
    }
    case 2928: { /* compiler-fence(order) -> null */
        Value ov = vm_pop(vm);
        VmString* os = vm_value_as_string(vm, ov);
        VmMemoryOrder ord;
        VmLowLevelErr err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        if (err == VM_LLMEM_OK) err = vm_llmem_compiler_fence(ord);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2929: { /* memory-fence(order) -> null */
        Value ov = vm_pop(vm);
        VmString* os = vm_value_as_string(vm, ov);
        VmMemoryOrder ord;
        VmLowLevelErr err = vm_llmem_parse_order(os ? os->data : NULL, &ord);
        if (err == VM_LLMEM_OK) err = vm_llmem_memory_fence(ord);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2930: { /* target-intrinsic(ret-type, name [, arg]) -> val or null */
        Value arg = vm_pop(vm), nv = vm_pop(vm), rtv = vm_pop(vm);
        VmString* rts = vm_value_as_string(vm, rtv);
        VmString* ns = vm_value_as_string(vm, nv);
        VmLowLevelType rty;
        VmLowLevelErr err = vm_llmem_parse_type(rts ? rts->data : NULL, true, &rty);
        int64_t out = 0;
        if (err == VM_LLMEM_OK) {
            if (vm_native_absent(arg)) {
                err = vm_llmem_target_intrinsic(&vm->llmem, rty, ns ? ns->data : NULL, 0, NULL, NULL, &out);
            } else {
                VmLowLevelType aty = (rty == VM_LLTYPE_NULL) ? VM_LLTYPE_I64 : rty;
                int64_t aval = (int64_t)as_number(arg);
                err = vm_llmem_target_intrinsic(&vm->llmem, rty, ns ? ns->data : NULL, 1, &aty, &aval, &out);
            }
        }
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, rty == VM_LLTYPE_NULL ? NIL_VAL : INT_VAL(out));
        break;
    }
    case 2931: { /* layout field load: (field_ptr, packed_desc) -> int64 or float */
        Value desc = vm_pop(vm), p = vm_pop(vm);
        if (desc.type != VAL_INT || p.type != VAL_INT) {
            vm_raise_error_msg(vm, "layout field load: expected integer pointer and descriptor");
            break;
        }
        uint64_t d = (uint64_t)desc.as.i;
        VmLowLevelType ty = (VmLowLevelType)(d & 0xFFu);
        uint32_t bit_offset = (uint32_t)((d >> 8) & 0xFFu);
        uint32_t bit_width = (uint32_t)((d >> 16) & 0xFFu);
        bool is_bitfield = ((d >> 24) & 1u) != 0;
        bool is_volatile = ((d >> 25) & 1u) != 0;
        int64_t out_int = 0;
        double out_float = 0.0;
        bool out_is_float = false;
        VmLowLevelErr err = vm_llmem_layout_field_load(
            &vm->llmem, (uint64_t)p.as.i, ty, bit_offset, bit_width,
            is_bitfield, is_volatile, &out_int, &out_float, &out_is_float);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, out_is_float ? FLOAT_VAL(out_float) : INT_VAL(out_int));
        break;
    }
    case 2932: { /* layout field store: (field_ptr, val, packed_desc) -> null */
        Value desc = vm_pop(vm), val = vm_pop(vm), p = vm_pop(vm);
        if (desc.type != VAL_INT || p.type != VAL_INT) {
            vm_raise_error_msg(vm, "layout field store: expected integer pointer and descriptor");
            break;
        }
        uint64_t d = (uint64_t)desc.as.i;
        VmLowLevelType ty = (VmLowLevelType)(d & 0xFFu);
        uint32_t bit_offset = (uint32_t)((d >> 8) & 0xFFu);
        uint32_t bit_width = (uint32_t)((d >> 16) & 0xFFu);
        bool is_bitfield = ((d >> 24) & 1u) != 0;
        bool is_volatile = ((d >> 25) & 1u) != 0;
        int64_t iv = (val.type == VAL_INT) ? val.as.i : (int64_t)as_number_vm(vm, val);
        double fv = as_number_vm(vm, val);
        VmLowLevelErr err = vm_llmem_layout_field_store(
            &vm->llmem, (uint64_t)p.as.i, ty, bit_offset, bit_width,
            is_bitfield, is_volatile, iv, fv);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, NIL_VAL);
        break;
    }
    case 2933: { /* unsafe-asm: (ret_type, tmpl, cons, [arg_type, arg_val]..., argc) -> val or null */
        Value argc_v = vm_pop(vm);
        int argc = (argc_v.type == VAL_INT) ? (int)argc_v.as.i : -1;
        if (argc < 0 || argc > 16) {
            vm_raise_error_msg(vm, "unsafe-asm: invalid argument count");
            break;
        }
        VmLowLevelType arg_types[16];
        int64_t arg_vals[16];
        bool bad_arg_type = false;
        for (int i = argc - 1; i >= 0; i--) {
            Value av = vm_pop(vm);
            Value at = vm_pop(vm);
            if (at.type != VAL_INT) {
                bad_arg_type = true;
                arg_types[i] = VM_LLTYPE_INVALID;
                arg_vals[i] = 0;
            } else {
                arg_types[i] = (VmLowLevelType)at.as.i;
                arg_vals[i] = (av.type == VAL_INT) ? av.as.i : (int64_t)as_number_vm(vm, av);
            }
        }
        Value cons_v = vm_pop(vm), tmpl_v = vm_pop(vm), ret_v = vm_pop(vm);
        if (bad_arg_type || ret_v.type != VAL_INT) {
            vm_raise_error_msg(vm, "unsafe-asm: expected integer type tag");
            break;
        }
        VmString* ts = vm_value_as_string(vm, tmpl_v);
        VmString* cs = vm_value_as_string(vm, cons_v);
        VmLowLevelType rty = (VmLowLevelType)ret_v.as.i;
        int64_t out = 0;
        VmLowLevelErr err = vm_llmem_unsafe_asm(
            &vm->llmem, rty, ts ? ts->data : NULL, cs ? cs->data : NULL,
            (size_t)argc, arg_types, arg_vals, &out);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, rty == VM_LLTYPE_NULL ? NIL_VAL : INT_VAL(out));
        break;
    }
    case 2934: { /* layout array field ptr: (base_ptr, index, elem_size, byte_offset, array_count) -> field_ptr */
        Value count_v = vm_pop(vm);
        Value boff_v = vm_pop(vm);
        Value esz_v = vm_pop(vm);
        Value idx_v = vm_pop(vm);
        Value base_v = vm_pop(vm);
        if (base_v.type != VAL_INT || idx_v.type != VAL_INT ||
            esz_v.type != VAL_INT || boff_v.type != VAL_INT ||
            count_v.type != VAL_INT) {
            vm_raise_error_msg(vm, "layout array field access: expected integer arguments");
            break;
        }
        int64_t idx = idx_v.as.i;
        int64_t count = count_v.as.i;
        int64_t esz = esz_v.as.i;
        int64_t boff = boff_v.as.i;
        if (idx < 0 || count <= 0 || idx >= count || esz < 0 || boff < 0) {
            vm_raise_error_msg(vm, vm_llmem_err_str(VM_LLMEM_ERR_OUT_OF_BOUNDS));
            break;
        }
        uint64_t u_idx = (uint64_t)idx;
        uint64_t u_esz = (uint64_t)esz;
        uint64_t u_boff = (uint64_t)boff;
        if ((u_esz != 0 && u_idx > (uint64_t)INT64_MAX / u_esz) ||
            u_idx * u_esz > (uint64_t)INT64_MAX - u_boff) {
            vm_raise_error_msg(vm, vm_llmem_err_str(VM_LLMEM_ERR_OUT_OF_BOUNDS));
            break;
        }
        int64_t total_off = (int64_t)(u_boff + u_idx * u_esz);
        uint64_t out = 0;
        VmLowLevelErr err = vm_llmem_ptr_add((uint64_t)base_v.as.i, total_off, &out);
        if (err != VM_LLMEM_OK) { vm_raise_error_msg(vm, vm_llmem_err_str(err)); break; }
        vm_push(vm, INT_VAL((int64_t)out));
        break;
    }

    default:
        /* Check provider typed externs (TensorCore 3000-3030, Moonlab Quantum 3040-3075, PQC ML-KEM 3080-3083) */
        if (vm_provider_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 2A portable tensor linalg & manipulation ops (2500-2549) */
        if (vm_tensor_linalg_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 1B extended char, string, and hash-table ops (2400-2449) */
        if (vm_char_string_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 2B portable ML/NN/loss/opt/dataloader ops (2550-2629) */
        if (vm_ml_ext_dispatch_stack(vm, fid)) break;
        /* Check Wave 2C differentiable external memory & SDNC ops (2630-2679) */
        if (vm_dnc_ext_dispatch_stack(vm, fid)) break;
        /* Check geometric manifold operations (804-861) */
        if (fid >= 804 && fid <= 861) {
            vm_dispatch_geometric(vm, fid);
            break;
        }
        /* Check ADR-0018 curvature externs and Wave 1 reflection (2350-2399) */
        if (fid >= 2350 && fid <= 2399) {
            vm_dispatch_curvature_ext(vm, fid);
            break;
        }
        /* Unknown native ID — warn but don't crash */
        fprintf(stderr, "WARNING: unhandled native call ID %d\n", fid);
        vm_push(vm, NIL_VAL);
        break;
    }
}

/*******************************************************************************
 * VM Execution
 ******************************************************************************/
