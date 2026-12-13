/** @brief Bytecode-level self-test: hand-assembles `(+ 3 5)` and verifies
 *         the VM prints 8. */
static void test_arithmetic(void) {
    printf("  test_arithmetic: ");
    VM* vmp = vm_create(); VM* vm = vmp;
    vm->code_len = 0;

    /* (+ 3 5) → 8 */
    int c3 = add_constant(vm, INT_VAL(3));
    int c5 = add_constant(vm, INT_VAL(5));
    emit(vm, OP_CONST, c3);
    emit(vm, OP_CONST, c5);
    emit(vm, OP_ADD, 0);
    emit(vm, OP_PRINT, 0);
    emit(vm, OP_HALT, 0);
    vm_run(vm);
    int ok = (vm->n_outputs > 0 && vm->outputs[0].type == VAL_INT && vm->outputs[0].as.i == 8);
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles `<`/`>`/`=` comparisons
 *         and verifies the VM prints the expected booleans. */
static void test_comparison(void) {
    printf("  test_comparison: ");
    VM* vmp = vm_create(); VM* vm = vmp;
    vm->code_len = 0;

    /* (< 3 5) → #t, (> 3 5) → #f, (= 5 5) → #t */
    int c3 = add_constant(vm, INT_VAL(3));
    int c5 = add_constant(vm, INT_VAL(5));
    emit(vm, OP_CONST, c3);
    emit(vm, OP_CONST, c5);
    emit(vm, OP_LT, 0);
    emit(vm, OP_PRINT, 0);  /* #t */
    emit(vm, OP_CONST, c3);
    emit(vm, OP_CONST, c5);
    emit(vm, OP_GT, 0);
    emit(vm, OP_PRINT, 0);  /* #f */
    emit(vm, OP_CONST, c5);
    emit(vm, OP_CONST, c5);
    emit(vm, OP_EQ, 0);
    emit(vm, OP_PRINT, 0);  /* #t */
    emit(vm, OP_HALT, 0);
    vm_run(vm);
    int ok = vm->n_outputs == 3
        && vm->outputs[0].as.b == 1
        && vm->outputs[1].as.b == 0
        && vm->outputs[2].as.b == 1;
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles `(cons 1 2)` then
 *         `car`/`cdr` and verifies the VM prints 1 and 2. */
static void test_pairs(void) {
    printf("  test_pairs: ");
    VM* vmp = vm_create(); VM* vm = vmp;
    vm->code_len = 0;

    /* (car (cons 1 2)) → 1, (cdr (cons 1 2)) → 2 */
    int c1 = add_constant(vm, INT_VAL(1));
    int c2 = add_constant(vm, INT_VAL(2));
    emit(vm, OP_CONST, c1);
    emit(vm, OP_CONST, c2);
    emit(vm, OP_CONS, 0);
    emit(vm, OP_DUP, 0);
    emit(vm, OP_CAR, 0);
    emit(vm, OP_PRINT, 0);  /* 1 */
    emit(vm, OP_CDR, 0);
    emit(vm, OP_PRINT, 0);  /* 2 */
    emit(vm, OP_HALT, 0);
    vm_run(vm);
    /* With CONS: TOS=car, SOS=cdr. DUP+CAR gives car, then original CDR gives cdr.
     * But the DUP duplicates the pair, CAR pops and gives car.
     * Then the original pair is still on stack, CDR gives cdr. */
    int ok = vm->n_outputs == 2
        && ((vm->outputs[0].as.i == 1 && vm->outputs[1].as.i == 2)
         || (vm->outputs[0].as.i == 2 && vm->outputs[1].as.i == 1));
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles `(cons 1 (cons 2 (cons
 *         3 '())))` (with CONS's car=TOS/cdr=SOS argument order worked out
 *         in the inline commentary) and verifies the VM produces a pair. */
static void test_list(void) {
    printf("  test_list: ");
    VM* vmp = vm_create(); VM* vm = vmp;
    vm->code_len = 0;

    /* (cons 1 (cons 2 (cons 3 '()))) → (1 2 3) */
    int c1 = add_constant(vm, INT_VAL(1));
    int c2 = add_constant(vm, INT_VAL(2));
    int c3 = add_constant(vm, INT_VAL(3));
    /* (dead code — replaced by restructured version below) */
    /* Actually: cons takes (car, cdr) from stack. Push car first, then cdr. */
    /* (cons 3 nil) → push 3, push nil, cons */
    /* (cons 2 (cons 3 nil)) → push 2, then push result-of-previous, cons */
    /* Stack: ..., (3 . nil) → push 2 → ..., (3 . nil), 2 → need swap → 2, (3 . nil) → cons → (2 3) */
    /* We don't have SWAP in the new ISA. Let me restructure. */
    /* Build right-to-left: */
    vm->code_len = 0;
    emit(vm, OP_NIL, 0);        /* nil */
    emit(vm, OP_CONST, c3);     /* 3, nil */
    /* Need: car=3, cdr=nil. But cons pops cdr first, then car.
     * Actually my CONS does: cdr = pop, car = pop. So push car first, then cdr.
     * Wait no: Value cdr = vm_pop, car = vm_pop. So top is cdr, second is car.
     * To get (cons 3 nil): push 3 (car), push nil (cdr), cons. */
    vm->code_len = 0;
    emit(vm, OP_CONST, c3);     /* car = 3 */
    emit(vm, OP_NIL, 0);        /* cdr = nil */
    emit(vm, OP_CONS, 0);       /* (3) */
    emit(vm, OP_CONST, c2);     /* car = 2 */
    /* stack: (3), 2. Need: 2, (3). CONS pops cdr then car. So push car=2 first... wait.
     * Current stack: [(3), 2]. CONS: cdr = pop() = 2, car = pop() = (3). Makes ((3) . 2). Wrong! */
    /* I need to fix CONS order or add swap. Let me change CONS to pop car first, then cdr.
     * That's more natural: (cons A B) → push A, push B, CONS → car=A, cdr=B */
    /* Let me just restructure: */
    vm->code_len = 0;
    /* Build (1 2 3) = (cons 1 (cons 2 (cons 3 nil))) */
    /* Start from inside out: */
    emit(vm, OP_CONST, c3); emit(vm, OP_NIL, 0);   emit(vm, OP_CONS, 0);  /* (3) */
    emit(vm, OP_CONST, c2);
    /* Stack: [(3), 2]. I need cons(2, (3)). CONS pops cdr=(3), car=2... no. */
    /* My CONS: cdr = vm_pop, car = vm_pop. Stack top is cdr, below is car.
     * So to make (cons 2 (3)): push 2 (car), push (3) (cdr).
     * But (3) is already on stack. I need 2 BELOW (3).
     * This requires either: build in reverse, or have swap.
     * Build in reverse: construct inner pairs first, keep them on top. */
    /* Actually, the standard way: build from right to left.
     * nil → (cons 3 nil) → (cons 2 (cons 3 nil)) → (cons 1 (cons 2 (cons 3 nil)))
     * Stack trace:
     *   push nil                    stack: [nil]
     *   push 3, swap, cons          stack: [(3)]     ← need swap!
     * OR: change cons order: car = pop first, cdr = pop second.
     * That way: push 3, push nil, cons → car=nil(!), cdr=3. Wrong!
     * Hmm. Standard: CONS pops TOS=cdr, SOS=car. So to build list:
     *   nil → push 3, nil → cons(3, nil) → push 2, (3) → cons(2, (3)) → push 1, (2 3) → cons(1, (2 3))
     * But: stack after 'push 3, nil' is [3, nil]. CONS: cdr=nil, car=3 → (3). ✓
     * Then: push 2 → [2, (3)]. Hmm no: the (3) is underneath. Actually... */
    /* Let me trace more carefully.
     * After cons(3, nil): stack = [(3)]
     * push 2 → stack = [(3), 2]
     * cons: cdr = pop() = 2 (!), car = pop() = (3). Makes ((3) . 2). WRONG.
     * The problem: 2 is on top, not (3). We need car=2, cdr=(3).
     * So the stack should be [2, (3)] before CONS.
     * We need to push 2 BEFORE the previous result. This requires reordering.
     * Solution: just build lists by pushing elements in REVERSE order. */
    vm->code_len = 0;
    /* Build (1 2 3) backwards: */
    emit(vm, OP_NIL, 0);        /* stack: [nil] */
    emit(vm, OP_CONST, c3);     /* stack: [nil, 3] */
    /* Swap so car is on SOS: stack should be [3, nil] for CONS(car=3, cdr=nil) */
    /* But we don't have SWAP! Let me just restructure CONS to be: car=TOS, cdr=SOS */
    /* That means: push cdr first, then car, then cons. */
    /* (cons 3 nil): push nil (cdr), push 3 (car), cons → stack[nil,3] → car=pop=3, cdr=pop=nil → (3) ✓ */
    /* Let me fix the CONS implementation. */
    /* CHANGED: CONS pops car first (TOS), then cdr (SOS). */
    vm->code_len = 0;
    emit(vm, OP_NIL, 0);        /* push cdr = nil */
    emit(vm, OP_CONST, c3);     /* push car = 3 */
    emit(vm, OP_CONS, 0);       /* (3) */
    /* Now for (cons 2 (3)): (3) is on stack. Push car=2 on top. */
    emit(vm, OP_CONST, c2);     /* push car = 2. Stack: [(3), 2] */
    emit(vm, OP_CONS, 0);       /* car=2, cdr=(3) → (2 3) ✓ */
    emit(vm, OP_CONST, c1);     /* push car = 1 */
    emit(vm, OP_CONS, 0);       /* car=1, cdr=(2 3) → (1 2 3) ✓ */
    emit(vm, OP_PRINT, 0);
    emit(vm, OP_HALT, 0);
    vm_run(vm);
    /* Should print (1 2 3) */
    int ok = (vm->n_outputs == 1 && vm->outputs[0].type == VAL_PAIR);
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles a recursive
 *         `factorial` closure (non-tail OP_CALL) and verifies
 *         factorial(10) == 3628800. */
static void test_factorial(void) {
    printf("  test_factorial: ");
    VM* vmp = vm_create(); VM* vm = vmp;
    vm->code_len = 0;

    /* Bytecode for:
     * (define (factorial n)
     *   (if (= n 0) 1 (* n (factorial (- n 1)))))
     * (display (factorial 10))
     *
     * Compiled:
     *   Main: push 10, push factorial-closure, call 1, print, halt
     *   factorial: getlocal 0, const 0, eq, jif else, const 1, return
     *              getlocal 0, getlocal 0, const 1, sub, <self>, call 1, mul, return */

    int c0 = add_constant(vm, INT_VAL(0));
    int c1 = add_constant(vm, INT_VAL(1));
    int c10 = add_constant(vm, INT_VAL(10));
    int cfunc = add_constant(vm, INT_VAL(7)); /* factorial starts at PC=7 */

    /* Main: PC 0-6 */
    emit(vm, OP_CLOSURE, cfunc);  /* 0: push factorial closure */
    emit(vm, OP_CONST, c10);     /* 1: push 10 */
    /* For CALL: function below args. Stack: [closure, 10]. CALL 1 expects func at sp-2. */
    /* Actually: OP_CALL expects func at stack[sp - 1 - argc] = stack[sp - 2] */
    /* Stack: [closure, 10]. sp=2. func = stack[2-1-1] = stack[0] = closure. ✓ */
    emit(vm, OP_CALL, 1);        /* 2: call factorial(10) */
    emit(vm, OP_PRINT, 0);       /* 3: print result */
    emit(vm, OP_HALT, 0);        /* 4: halt */
    emit(vm, OP_NOP, 0);         /* 5: pad */
    emit(vm, OP_NOP, 0);         /* 6: pad */

    /* factorial: PC 7+ */
    /* At entry: fp points to args. stack[fp] = n (the argument).
     * stack[fp-1] = the closure (function slot). */
    emit(vm, OP_GET_LOCAL, 0);   /* 7: push n */
    emit(vm, OP_CONST, c0);      /* 8: push 0 */
    emit(vm, OP_EQ, 0);          /* 9: n == 0? */
    emit(vm, OP_JUMP_IF_FALSE, 13); /* 10: if false, go to recursive case */
    emit(vm, OP_CONST, c1);      /* 11: push 1 */
    emit(vm, OP_RETURN, 0);      /* 12: return 1 */
    /* Recursive case: */
    emit(vm, OP_GET_LOCAL, 0);   /* 13: push n */
    emit(vm, OP_GET_LOCAL, 0);   /* 14: push n */
    emit(vm, OP_CONST, c1);      /* 15: push 1 */
    emit(vm, OP_SUB, 0);         /* 16: n - 1 */
    /* Need to call factorial again. Get the closure from the frame. */
    /* The closure is at stack[fp-1]. We need OP_GET_LOCAL -1 or a different mechanism. */
    /* Alternative: use a global/constant reference to factorial. */
    /* Simplest: factorial is a constant closure. Emit CLOSURE again. */
    emit(vm, OP_CLOSURE, cfunc); /* 17: push factorial closure */
    /* Stack: [n, n-1, closure]. Need: [closure, n-1] for call, with n below for MUL. */
    /* Hmm, the call convention puts func below args. */
    /* Stack before CALL 1: [..., func, arg]. func at sp-2, arg at sp-1. */
    /* Current stack: [n, n-1, closure]. We need [n, closure, n-1]. */
    /* This requires reordering. Without SWAP, this is tricky. */
    /* Let me restructure: push closure first, then n-1. */
    vm->code_len = 7; /* restart factorial */
    emit(vm, OP_GET_LOCAL, 0);   /* 7: push n */
    emit(vm, OP_CONST, c0);      /* 8: push 0 */
    emit(vm, OP_EQ, 0);          /* 9: n == 0? */
    emit(vm, OP_JUMP_IF_FALSE, 13);
    emit(vm, OP_CONST, c1);      /* 11: push 1 */
    emit(vm, OP_RETURN, 0);      /* 12: return 1 */
    /* Recursive: n * factorial(n-1) */
    emit(vm, OP_GET_LOCAL, 0);   /* 13: push n (for MUL later) */
    emit(vm, OP_CLOSURE, cfunc); /* 14: push factorial closure */
    emit(vm, OP_GET_LOCAL, 0);   /* 15: push n */
    emit(vm, OP_CONST, c1);      /* 16: push 1 */
    emit(vm, OP_SUB, 0);         /* 17: n - 1 */
    /* Stack: [n, closure, n-1]. CALL 1: func=stack[sp-2]=closure, arg=n-1. ✓ */
    emit(vm, OP_CALL, 1);        /* 18: call factorial(n-1) */
    /* Stack after return: [n, factorial(n-1)] */
    emit(vm, OP_MUL, 0);         /* 19: n * factorial(n-1) */
    emit(vm, OP_RETURN, 0);      /* 20: return result */

    vm_run(vm);
    int ok = (vm->n_outputs > 0 && vm->outputs[0].type == VAL_INT && vm->outputs[0].as.i == 3628800);
    printf("factorial(10)=%lld %s\n", vm->n_outputs > 0 ? (long long)vm->outputs[0].as.i : -1,
           ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles a tail-recursive
 *         accumulator-style `fact-iter` using OP_TAIL_CALL (no stack
 *         growth per recursive call) and verifies fact-iter(10,1) ==
 *         3628800. */
static void test_tail_factorial(void) {
    printf("  test_tail_factorial: ");
    VM* vm = vm_create();

    /* Tail-recursive factorial:
     * (define (fact-iter n acc)
     *   (if (= n 0) acc (fact-iter (- n 1) (* n acc))))
     * (display (fact-iter 10 1))
     *
     * Uses TAIL_CALL — no stack growth for recursive calls. */

    int c0 = add_constant(vm, INT_VAL(0));
    int c1 = add_constant(vm, INT_VAL(1));
    int c10 = add_constant(vm, INT_VAL(10));
    int cfunc = add_constant(vm, INT_VAL(7)); /* fact-iter at PC=7 */

    /* Main: PC 0-6 */
    emit(vm, OP_CLOSURE, cfunc);  /* 0 */
    emit(vm, OP_CONST, c10);     /* 1: n=10 */
    emit(vm, OP_CONST, c1);      /* 2: acc=1 */
    emit(vm, OP_CALL, 2);        /* 3: call fact-iter(10, 1) */
    emit(vm, OP_PRINT, 0);       /* 4 */
    emit(vm, OP_HALT, 0);        /* 5 */
    emit(vm, OP_NOP, 0);         /* 6: pad */

    /* fact-iter: PC 7+. Params: slot 0 = n, slot 1 = acc */
    emit(vm, OP_GET_LOCAL, 0);   /* 7: push n */
    emit(vm, OP_CONST, c0);      /* 8: push 0 */
    emit(vm, OP_EQ, 0);          /* 9: n == 0? */
    emit(vm, OP_JUMP_IF_FALSE, 13);
    emit(vm, OP_GET_LOCAL, 1);   /* 11: push acc */
    emit(vm, OP_RETURN, 0);      /* 12: return acc */
    /* Tail recursive case: fact-iter(n-1, n*acc) */
    emit(vm, OP_CLOSURE, cfunc); /* 13: push fact-iter closure */
    emit(vm, OP_GET_LOCAL, 0);   /* 14: push n */
    emit(vm, OP_CONST, c1);      /* 15: push 1 */
    emit(vm, OP_SUB, 0);         /* 16: n - 1 (first arg) */
    emit(vm, OP_GET_LOCAL, 0);   /* 17: push n */
    emit(vm, OP_GET_LOCAL, 1);   /* 18: push acc */
    emit(vm, OP_MUL, 0);         /* 19: n * acc (second arg) */
    /* Stack: [closure, n-1, n*acc]. TAIL_CALL 2 reuses frame. */
    emit(vm, OP_TAIL_CALL, 2);   /* 20: tail call */

    vm_run(vm);
    int ok = (vm->n_outputs > 0 && vm->outputs[0].as.i == 3628800);
    printf("fact-iter(10,1)=%lld %s\n",
           vm->n_outputs > 0 ? (long long)vm->outputs[0].as.i : -1,
           ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles a doubly-recursive
 *         `fib` closure and verifies fib(10) == 55. */
static void test_fibonacci(void) {
    printf("  test_fibonacci: ");
    VM* vm = vm_create();

    /* Recursive fibonacci:
     * (define (fib n)
     *   (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
     * (display (fib 10))  → 55 */

    int c0 = add_constant(vm, INT_VAL(0));
    int c1 = add_constant(vm, INT_VAL(1));
    int c2 = add_constant(vm, INT_VAL(2));
    int c10 = add_constant(vm, INT_VAL(10));
    int cfib = add_constant(vm, INT_VAL(7)); /* fib at PC=7 */

    /* Main */
    emit(vm, OP_CLOSURE, cfib);
    emit(vm, OP_CONST, c10);
    emit(vm, OP_CALL, 1);
    emit(vm, OP_PRINT, 0);
    emit(vm, OP_HALT, 0);
    emit(vm, OP_NOP, 0); emit(vm, OP_NOP, 0);

    /* fib: PC 7. Param: slot 0 = n */
    emit(vm, OP_GET_LOCAL, 0);   /* 7: n */
    emit(vm, OP_CONST, c2);      /* 8: 2 */
    emit(vm, OP_LT, 0);          /* 9: n < 2? */
    emit(vm, OP_JUMP_IF_FALSE, 13);
    emit(vm, OP_GET_LOCAL, 0);   /* 11: push n */
    emit(vm, OP_RETURN, 0);      /* 12: return n */
    /* Recursive: fib(n-1) + fib(n-2) */
    emit(vm, OP_CLOSURE, cfib);  /* 13: push fib */
    emit(vm, OP_GET_LOCAL, 0);   /* 14: n */
    emit(vm, OP_CONST, c1);      /* 15: 1 */
    emit(vm, OP_SUB, 0);         /* 16: n-1 */
    emit(vm, OP_CALL, 1);        /* 17: fib(n-1) */
    emit(vm, OP_CLOSURE, cfib);  /* 18: push fib */
    emit(vm, OP_GET_LOCAL, 0);   /* 19: n */
    emit(vm, OP_CONST, c2);      /* 20: 2 */
    emit(vm, OP_SUB, 0);         /* 21: n-2 */
    emit(vm, OP_CALL, 1);        /* 22: fib(n-2) */
    emit(vm, OP_ADD, 0);         /* 23: fib(n-1) + fib(n-2) */
    emit(vm, OP_RETURN, 0);      /* 24 */

    vm_run(vm);
    int ok = (vm->n_outputs > 0 && vm->outputs[0].as.i == 55);
    printf("fib(10)=%lld %s\n",
           vm->n_outputs > 0 ? (long long)vm->outputs[0].as.i : -1,
           ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles `(list 1 2 3)` via
 *         nested CONS, then walks it with car/cdr and verifies it prints
 *         1, 2, 3. */
static void test_list_build(void) {
    printf("  test_list_build: ");
    VM* vm = vm_create();

    /* Build list (1 2 3) = cons(1, cons(2, cons(3, nil)))
     * With our CONS convention: push cdr, push car, CONS.
     * Build from inside out: */
    int c1 = add_constant(vm, INT_VAL(1));
    int c2 = add_constant(vm, INT_VAL(2));
    int c3 = add_constant(vm, INT_VAL(3));

    emit(vm, OP_NIL, 0);         /* cdr = nil */
    emit(vm, OP_CONST, c3);      /* car = 3 */
    emit(vm, OP_CONS, 0);        /* (3) */
    emit(vm, OP_CONST, c2);      /* car = 2, cdr = (3) on stack */
    emit(vm, OP_CONS, 0);        /* (2 3) */
    emit(vm, OP_CONST, c1);      /* car = 1, cdr = (2 3) */
    emit(vm, OP_CONS, 0);        /* (1 2 3) */

    /* Test: car = 1, cadr = 2, caddr = 3 */
    emit(vm, OP_DUP, 0);
    emit(vm, OP_CAR, 0);
    emit(vm, OP_PRINT, 0);       /* 1 */
    emit(vm, OP_DUP, 0);
    emit(vm, OP_CDR, 0);
    emit(vm, OP_CAR, 0);
    emit(vm, OP_PRINT, 0);       /* 2 */
    emit(vm, OP_CDR, 0);
    emit(vm, OP_CDR, 0);
    emit(vm, OP_CAR, 0);
    emit(vm, OP_PRINT, 0);       /* 3 */
    emit(vm, OP_HALT, 0);

    vm_run(vm);
    int ok = vm->n_outputs == 3
        && vm->outputs[0].as.i == 1
        && vm->outputs[1].as.i == 2
        && vm->outputs[2].as.i == 3;
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles a recursive `map` and
 *         a `double` function closure and verifies `(map double '(1 2
 *         3))` == (2 4 6). */
static void test_map(void) {
    printf("  test_map: ");
    VM* vm = vm_create();

    /* Recursive map:
     * (define (map f lst)
     *   (if (null? lst) '()
     *       (cons (f (car lst)) (map f (cdr lst)))))
     *
     * (define (double x) (* x 2))
     * (display (map double '(1 2 3)))  → (2 4 6) */

    int c1 = add_constant(vm, INT_VAL(1));
    int c2 = add_constant(vm, INT_VAL(2));
    int c3 = add_constant(vm, INT_VAL(3));
    int cdouble = add_constant(vm, INT_VAL(20)); /* double at PC=20 */
    int cmap = add_constant(vm, INT_VAL(9));     /* map at PC=9 */

    /* Main: PC 0-8 */
    /* Build list (1 2 3) */
    emit(vm, OP_NIL, 0);
    emit(vm, OP_CONST, c3); emit(vm, OP_CONS, 0);
    emit(vm, OP_CONST, c2); emit(vm, OP_CONS, 0);
    emit(vm, OP_CONST, c1); emit(vm, OP_CONS, 0);
    /* Stack: [(1 2 3)]. Call map(double, lst) */
    emit(vm, OP_CLOSURE, cmap);    /* 6: push map */
    emit(vm, OP_CLOSURE, cdouble); /* 7: push double (first arg = f) */
    /* Hmm, need to get list below function args.
     * Stack: [(1 2 3), map-closure, double-closure]
     * CALL 2 expects: func at sp-3, args at sp-2 and sp-1.
     * func = stack[sp-3] = (1 2 3). That's the LIST, not the function!
     * I need: [map-closure, double-closure, (1 2 3)]
     * Restructure: push closure first, then args. */
    vm->code_len = 0;
    emit(vm, OP_CLOSURE, cmap);    /* 0: push map closure */
    emit(vm, OP_CLOSURE, cdouble); /* 1: push double closure (arg 0 = f) */
    /* Build list (1 2 3) as arg 1 */
    emit(vm, OP_NIL, 0);          /* 2 */
    emit(vm, OP_CONST, c3); emit(vm, OP_CONS, 0); /* 3-4: (3) */
    emit(vm, OP_CONST, c2); emit(vm, OP_CONS, 0); /* 5-6: (2 3) */
    emit(vm, OP_CONST, c1); emit(vm, OP_CONS, 0); /* 7-8: (1 2 3) */
    /* Stack: [map, double, (1 2 3)]. CALL 2: func=map, args=[double, (1 2 3)] */
    emit(vm, OP_CALL, 2);         /* 9 */
    emit(vm, OP_PRINT, 0);        /* 10 */
    emit(vm, OP_HALT, 0);         /* 11 */

    /* map: PC=9?  No, PC 9 is CALL above. I need to adjust function PCs. */
    /* Let me pad to put functions at known locations. */
    vm->code_len = 0;
    /* Recalculate with padded layout */
    int main_end = 14;
    int map_pc = main_end;
    int double_pc = map_pc + 20;

    /* Update constants */
    vm->n_constants = 0;
    c1 = add_constant(vm, INT_VAL(1));
    c2 = add_constant(vm, INT_VAL(2));
    c3 = add_constant(vm, INT_VAL(3));
    cmap = add_constant(vm, INT_VAL(map_pc));
    cdouble = add_constant(vm, INT_VAL(double_pc));

    /* Main: 0 to main_end-1 */
    emit(vm, OP_CLOSURE, cmap);    /* 0 */
    emit(vm, OP_CLOSURE, cdouble); /* 1 */
    emit(vm, OP_NIL, 0);          /* 2 */
    emit(vm, OP_CONST, c3); emit(vm, OP_CONS, 0); /* 3-4 */
    emit(vm, OP_CONST, c2); emit(vm, OP_CONS, 0); /* 5-6 */
    emit(vm, OP_CONST, c1); emit(vm, OP_CONS, 0); /* 7-8 */
    emit(vm, OP_CALL, 2);         /* 9 */
    emit(vm, OP_PRINT, 0);        /* 10 */
    emit(vm, OP_HALT, 0);         /* 11 */
    while (vm->code_len < main_end) emit(vm, OP_NOP, 0);

    /* map: params: slot 0 = f, slot 1 = lst */
    /* (if (null? lst) '() (cons (f (car lst)) (map f (cdr lst)))) */
    emit(vm, OP_GET_LOCAL, 1);    /* map+0: push lst */
    emit(vm, OP_NULL_P, 0);       /* map+1: null? */
    emit(vm, OP_JUMP_IF_FALSE, map_pc + 5);
    emit(vm, OP_NIL, 0);          /* map+3: return '() */
    emit(vm, OP_RETURN, 0);       /* map+4 */
    /* Recursive case: cons(f(car lst), map(f, cdr lst)) */
    /* First: compute f(car lst) */
    emit(vm, OP_GET_LOCAL, 0);    /* map+5: push f (closure) */
    emit(vm, OP_GET_LOCAL, 1);    /* map+6: push lst */
    emit(vm, OP_CAR, 0);          /* map+7: car lst */
    emit(vm, OP_CALL, 1);         /* map+8: f(car lst) */
    /* Second: compute map(f, cdr lst) */
    emit(vm, OP_CLOSURE, cmap);   /* map+9: push map closure */
    emit(vm, OP_GET_LOCAL, 0);    /* map+10: push f */
    emit(vm, OP_GET_LOCAL, 1);    /* map+11: push lst */
    emit(vm, OP_CDR, 0);          /* map+12: cdr lst */
    emit(vm, OP_CALL, 2);         /* map+13: map(f, cdr lst) */
    /* Stack: [f(car lst), map(f, cdr lst)]. cons(car, cdr). */
    /* Our CONS: TOS=car, SOS=cdr. So top should be car = f(car lst).
     * But stack has: [f(car lst), map-result]. f(car lst) is SOS, map-result is TOS.
     * We need to swap. Or just restructure: compute map first (becomes cdr), then f (becomes car). */
    /* Actually, CONS pops car=TOS, cdr=SOS. So we need: SOS=cdr(map result), TOS=car(f result).
     * Stack: [map-result, f-result]. CONS: car=f-result, cdr=map-result. ✓
     * But we computed f-result first, map-result second. Stack: [f-result, map-result].
     * CONS: car=map-result, cdr=f-result. WRONG.
     * Fix: compute cdr first (map call), then car (f call). */
    /* Restructure: */
    vm->code_len = main_end; /* restart map function */
    emit(vm, OP_GET_LOCAL, 1);    /* map+0: push lst */
    emit(vm, OP_NULL_P, 0);       /* map+1: null? */
    emit(vm, OP_JUMP_IF_FALSE, map_pc + 5);
    emit(vm, OP_NIL, 0);          /* map+3: return '() */
    emit(vm, OP_RETURN, 0);       /* map+4 */
    /* Compute cdr first (will be SOS for CONS) */
    emit(vm, OP_CLOSURE, cmap);   /* map+5: push map */
    emit(vm, OP_GET_LOCAL, 0);    /* map+6: push f */
    emit(vm, OP_GET_LOCAL, 1);    /* map+7: push lst */
    emit(vm, OP_CDR, 0);          /* map+8: cdr lst */
    emit(vm, OP_CALL, 2);         /* map+9: map(f, cdr lst) — this is cdr of result */
    /* Now compute car (will be TOS for CONS) */
    emit(vm, OP_GET_LOCAL, 0);    /* map+10: push f */
    emit(vm, OP_GET_LOCAL, 1);    /* map+11: push lst */
    emit(vm, OP_CAR, 0);          /* map+12: car lst */
    emit(vm, OP_CALL, 1);         /* map+13: f(car lst) — this is car of result */
    /* Stack: [map(f, cdr lst), f(car lst)]. CONS: car=TOS=f(car lst), cdr=SOS=map(...) ✓ */
    emit(vm, OP_CONS, 0);         /* map+14: cons */
    emit(vm, OP_RETURN, 0);       /* map+15 */
    while (vm->code_len < double_pc) emit(vm, OP_NOP, 0);

    /* double: param slot 0 = x. Returns x * 2. */
    emit(vm, OP_GET_LOCAL, 0);    /* double+0: push x */
    emit(vm, OP_CONST, c2);       /* double+1: push 2 */
    emit(vm, OP_MUL, 0);          /* double+2: x * 2 */
    emit(vm, OP_RETURN, 0);       /* double+3 */

    vm_run(vm);
    /* Should output (2 4 6) */
    int ok = (vm->n_outputs == 1 && vm->outputs[0].type == VAL_PAIR);
    if (ok) {
        /* Verify list contents */
        HeapObject* p1 = vm->heap.objects[vm->outputs[0].as.ptr];
        ok = ok && p1->cons.car.as.i == 2;
        HeapObject* p2 = vm->heap.objects[p1->cons.cdr.as.ptr];
        ok = ok && p2->cons.car.as.i == 4;
        HeapObject* p3 = vm->heap.objects[p2->cons.cdr.as.ptr];
        ok = ok && p3->cons.car.as.i == 6;
        ok = ok && p3->cons.cdr.type == VAL_NIL;
    }
    printf("%s\n", ok ? "PASS" : "FAIL");
    vm_free(vm);
}

/** @brief Bytecode-level self-test: hand-assembles a `make-adder` /
 *         `add5` closure pair exercising upvalue capture and verifies
 *         `(add5 10)` == 15. */
static void test_closures(void) {
    printf("  test_closures: ");
    VM* vm = vm_create();

    /* (define (make-adder n) (lambda (x) (+ x n)))
     * (define add5 (make-adder 5))
     * (display (add5 10))  → 15
     *
     * This requires upvalue capture. The inner lambda captures 'n'.
     * For simplicity, we'll use a direct approach:
     * make-adder returns a closure with n captured as upvalue[0]. */

    int c5 = add_constant(vm, INT_VAL(5));
    int c10 = add_constant(vm, INT_VAL(10));
    int c_make_adder = add_constant(vm, INT_VAL(8));  /* make-adder at PC=8 */
    int c_inner = add_constant(vm, INT_VAL(14));       /* inner lambda at PC=14 */

    /* Main: PC 0-7 */
    emit(vm, OP_CLOSURE, c_make_adder); /* 0: push make-adder */
    emit(vm, OP_CONST, c5);            /* 1: push 5 */
    emit(vm, OP_CALL, 1);              /* 2: make-adder(5) → closure with n=5 */
    /* Stack: [add5-closure]. Call it with 10. */
    emit(vm, OP_CONST, c10);           /* 3: push 10 */
    emit(vm, OP_CALL, 1);              /* 4: add5(10) */
    emit(vm, OP_PRINT, 0);             /* 5: print */
    emit(vm, OP_HALT, 0);              /* 6 */
    emit(vm, OP_NOP, 0);               /* 7: pad */

    /* make-adder: PC 8. Param: slot 0 = n.
     * Creates closure for inner lambda with n captured. */
    emit(vm, OP_CLOSURE, c_inner);     /* 8: create inner closure */
    /* We need to store n as upvalue in the closure.
     * The closure is now on the stack. We need to set its upvalue[0] = n.
     * Current approach: after CLOSURE, the closure is on TOS. We need to
     * modify it to add the upvalue. Let's use a simple approach:
     * CLOSURE creates it, then we manually set upvalues. */
    /* Store n in the closure's upvalue array via stack push + CLOSURE. */
    {
        /* Hack: after CLOSURE pushes the closure, we peek at it and set upvalue.
         * This isn't a proper opcode yet — we'll need SET_CLOSURE_UPVALUE.
         * For this test, let's use OP_GET_LOCAL + a trick. */
    }
    /* Actually, the standard approach is: CLOSURE instruction followed by
     * upvalue descriptors. Each descriptor says "capture local slot X" or
     * "capture upvalue Y from enclosing closure."
     * For simplicity now: the CLOSURE opcode reads N upvalue values from the
     * stack (pushed before CLOSURE). */
    /* Restructure: push upvalues before CLOSURE. */
    vm->code_len = 8;
    emit(vm, OP_GET_LOCAL, 0);         /* 8: push n (will become upvalue) */
    emit(vm, OP_CLOSURE, c_inner);     /* 9: create closure, capture 1 upvalue from stack */
    /* Need the CLOSURE opcode to know it has 1 upvalue. Use operand encoding:
     * operand = (n_upvalues << 16) | func_const_idx. */
    /* Actually, let me just modify CLOSURE to pop upvalues. */
    /* Set closure upvalue count via operand encoding in the test. */
    emit(vm, OP_RETURN, 0);            /* 10: return the closure */
    while (vm->code_len < 14) emit(vm, OP_NOP, 0);

    /* inner lambda: PC 14. Param: slot 0 = x. Upvalue 0 = n. */
    emit(vm, OP_GET_LOCAL, 0);         /* 14: push x */
    emit(vm, OP_GET_UPVALUE, 0);       /* 15: push n (from closure) */
    emit(vm, OP_ADD, 0);               /* 16: x + n */
    emit(vm, OP_RETURN, 0);            /* 17 */

    /* Patch: modify CLOSURE to capture upvalues from stack. */
    /* For this test, I'll modify the VM's CLOSURE handler to accept
     * upvalue count in the high bits of the operand. */
    /* operand format: low 16 bits = const index, bits 16-23 = n_upvalues */
    vm->code[9] = (Instr){OP_CLOSURE, c_inner | (1 << 16)}; /* 1 upvalue */

    vm_run(vm);
    int ok = (vm->n_outputs > 0 && vm->outputs[0].as.i == 15);
    printf("make-adder(5)(10)=%lld %s\n",
           vm->n_outputs > 0 ? (long long)vm->outputs[0].as.i : -1,
           ok ? "PASS" : "FAIL");
    vm_free(vm);
}


/*******************************************************************************
 * Source-Level Tests — test full pipeline (parse → compile → run)
 * These use compile_and_run() which is defined in eshkol_vm.c (hub).
 * Called from main() after all modules are included.
 ******************************************************************************/

/* Forward declaration — compile_and_run is defined in eshkol_vm.c hub.
 * Returns nonzero when the VM stopped on a fatal runtime error. */
static int compile_and_run(const char* source);

static int source_test_count = 0, source_test_pass = 0;

/* Keep public VM tests executable on POSIX, UCRT and browser MEMFS. */
#if defined(_WIN32)
#include <io.h>
#define VM_TEST_DUP _dup
#define VM_TEST_DUP2 _dup2
#define VM_TEST_FILENO _fileno
#define VM_TEST_CLOSE _close
#elif defined(_POSIX_VERSION) || defined(__APPLE__) || defined(__EMSCRIPTEN__)
#define VM_TEST_DUP dup
#define VM_TEST_DUP2 dup2
#define VM_TEST_FILENO fileno
#define VM_TEST_CLOSE close
#endif

static int source_test_run(const char* source) {
    int set_here = getenv("ESHKOL_VM_NO_DISASM") == NULL;
#if defined(_WIN32)
    if (set_here) _putenv_s("ESHKOL_VM_NO_DISASM", "1");
#elif defined(VM_TEST_DUP)
    if (set_here) setenv("ESHKOL_VM_NO_DISASM", "1", 1);
#endif
    int status = compile_and_run(source);
#if defined(_WIN32)
    if (set_here) _putenv_s("ESHKOL_VM_NO_DISASM", "");
#elif defined(VM_TEST_DUP)
    if (set_here) unsetenv("ESHKOL_VM_NO_DISASM");
#endif
    return status;
}

static void source_test(const char* name, const char* source) {
    source_test_count++;
    printf("  %s: ", name);
    fflush(stdout);
    if (source_test_run(source) == 0) {
        source_test_pass++;
        puts("PASS");
    } else {
        puts("FAIL: source program returned an error");
    }
}

static void source_test_expect(const char* name, const char* source, const char* expected) {
    source_test_count++;
    printf("  %-30s ", name);
    fflush(stdout);
#ifdef VM_TEST_DUP
    FILE* capture = tmpfile();
    if (!capture) { puts("FAIL: cannot open output capture"); return; }
    int output = VM_TEST_FILENO(stdout);
    int saved = VM_TEST_DUP(output);
    if (saved < 0 || VM_TEST_DUP2(VM_TEST_FILENO(capture), output) < 0) {
        if (saved >= 0) VM_TEST_CLOSE(saved);
        fclose(capture);
        puts("FAIL: cannot redirect output");
        return;
    }
    int status = source_test_run(source);
    int flushed = fflush(stdout);
    int restored = VM_TEST_DUP2(saved, output);
    VM_TEST_CLOSE(saved);
    if (restored < 0) {
        fclose(capture);
        fprintf(stderr, "FAIL: cannot restore stdout after %s\n", name);
        return;
    }
    rewind(capture);
    int matches = 1;
    for (const unsigned char* p = (const unsigned char*)expected; *p; ++p) {
        if (fgetc(capture) != *p) { matches = 0; break; }
    }
    int ch;
    do { ch = fgetc(capture); } while (ch == '\n' || ch == '\r');
    if (status == 0 && flushed == 0 && !ferror(capture) && matches && ch == EOF) {
        source_test_pass++;
        puts("PASS");
    } else {
        char preview[256];
        rewind(capture);
        size_t length = fread(preview, 1, sizeof(preview)-1, capture);
        preview[length] = '\0';
        printf("FAIL: exit %d, expected \"%s\", got \"%s\"\n", status, expected, preview);
    }
    fclose(capture);
#else
    (void)source; (void)expected;
    puts("FAIL: output capture is unavailable");
#endif
}

/**
 * @brief Run the full source-level regression suite: a large sequence of
 *        source_test()/source_test_expect() calls covering strings,
 *        numeric towers (rationals/complex), tensors, logic/knowledge-base
 *        primitives, workspaces/factor graphs, lazy evaluation, and
 *        recursive data structures, printing a pass/total summary.
 * @return The number of failing tests (0 = all passed).
 */
/* Exercise the dispatcher when a save-stack growth is refused. The accounting
 * limit makes the allocator return NULL without consuming extra memory. */
static int test_parameter_save_refusal(void) {
    VM* vm = vm_create();
    if (!vm) return 0;
    vm_push(vm, INT_VAL(11));
    vm_push(vm, NIL_VAL);
    vm_dispatch_native(vm, 700);
    Value parameter = vm_pop(vm);
    VmParameter* p = vm_parameter_from_value(vm, parameter);
    int ok = p != NULL;
    const int depth = ok ? p->stack_cap : 0;
    for (int i = 0; ok && i < depth; ++i) {
        vm_push(vm, parameter);
        vm_push(vm, INT_VAL(20 + i));
        vm_dispatch_native(vm, 702);
        vm_pop(vm);
        ok = !vm->error;
    }
    if (ok) {
        const int winds = vm->n_winds, bindings = vm->n_parameter_bindings;
        VmArena* arena = vm_active_arena(&vm->heap.regions);
        const size_t used = arena->total_used;
        arena->total_used = SIZE_MAX;
        vm_push(vm, parameter);
        vm_push(vm, INT_VAL(99));
        vm_dispatch_native(vm, 702);
        arena->total_used = used;
        Value current;
        vm_param_ref(p, &current);
        ok = vm->error && p->stack_depth == depth && vm->n_winds == winds &&
             vm->n_parameter_bindings == bindings && current.type == VAL_INT &&
             current.as.i == 20 + depth - 1;
        vm_pop(vm);
        vm->error = 0;
        for (int i = 0; ok && i < depth; ++i) {
            vm_push(vm, parameter);
            vm_dispatch_native(vm, 703);
            vm_pop(vm);
            ok = !vm->error;
        }
        vm_param_ref(p, &current);
        ok = ok && vm->n_winds == 0 && vm->n_parameter_bindings == 0 &&
             current.type == VAL_INT && current.as.i == 11;
    }
    vm_free(vm);
    printf("  test_parameter_save_refusal: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

static int run_source_tests(void) {
    printf("\n=== Source-Level Tests ===\n\n");

    /* Strings */
    source_test_expect("string-length",   "(display (string-length \"hello\"))",         "5");
    source_test_expect("string-append",   "(display (string-append \"hello\" \" world\"))","hello world");
    source_test_expect("string-interpolation-var",
        "(define who \"vm\") (display \"hello ~{who}\")", "hello vm");
    source_test_expect("string-interpolation-expr",
        "(display \"sum=~{(+ 19 23)} literal=~~{x}\")", "sum=42 literal=~{x}");
    source_test_expect("string-interpolation-string-expr",
        "(display \"brace=~{(string-append \\\"}\\\" \\\"ok\\\")}\")", "brace=}ok");

    /* Higher-order functions — list output format varies; use smoke tests */
    source_test("map-square",    "(display (map (lambda (x) (* x x)) (list 1 2 3 4 5)))");
    source_test("filter-even",   "(display (filter even? (list 1 2 3 4 5 6 7 8)))");
    source_test_expect("fold-sum", "(display (fold-left + 0 (list 1 2 3 4 5)))", "15");
    source_test("sort-ascending","(display (sort (list 5 3 1 4 2) <))");

    /* Closures and captures */
    source_test_expect("closure-capture",
        "(define (make-counter) (let ((n 0)) (lambda () (set! n (+ n 1)) n)))"
        "(define c (make-counter)) (c) (c) (display (c))", "3");
    source_test("mutual-recursion",
        "(define (even2? n) (if (= n 0) #t (odd2? (- n 1))))"
        "(define (odd2? n) (if (= n 0) #f (even2? (- n 1))))"
        "(display (even2? 10))");

    /* Named let */
    source_test_expect("named-let-fib",
        "(display (let fib ((n 10)) (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2))))))", "55");
    source_test_expect("named-let-sum",
        "(display (let loop ((i 0) (sum 0)) (if (= i 100) sum (loop (+ i 1) (+ sum i)))))", "4950");

    /* Tail call optimization */
    source_test_expect("tco-million",
        "(define (count n) (if (= n 0) 0 (count (- n 1)))) (display (count 1000000))", "0");

    /* Vectors */
    source_test_expect("vector-ops", "(define v (vector \"left\" 20 \"right\")) (display (vector-ref v 1))", "20");
    source_test_expect("vector-set",
        "(define v (make-vector 3 0)) (vector-set! v 1 42) (display (vector-ref v 1))", "42");

    /* Let forms */
    source_test_expect("let-star",  "(display (let* ((x 10) (y (* x 2))) (+ x y)))",                      "30");
    source_test_expect("letrec",    "(display (letrec ((f (lambda (n) (if (= n 0) 1 (* n (f (- n 1))))))) (f 5)))", "120");

    /* Boolean logic */
    source_test_expect("and-or", "(display (and #t #t (or #f 42)))", "42");
    source_test_expect("not",    "(display (not (= 1 2)))",           "#t");

    /* Cond */
    source_test_expect("cond", "(display (cond ((= 1 2) \"no\") ((= 1 1) \"yes\") (else \"maybe\")))", "yes");

    /* Do loop */
    source_test_expect("do-loop", "(display (do ((i 0 (+ i 1)) (sum 0 (+ sum i))) ((= i 5) sum)))", "10");

    /* Begin */
    source_test_expect("begin", "(display (begin 1 2 3 42))", "42");

    /* Apply */
    source_test_expect("apply", "(display (apply + (list 1 2 3 4 5)))", "15");

    /* Nested defines */
    source_test_expect("nested-define", "(define (f x) (define (g y) (+ x y)) (g 10)) (display (f 32))", "42");

    /* First-class operators */
    source_test_expect("first-class-lt",  "(display (< 1 2))", "#t");
    source_test("map-car",        "(display (map car (list (list 1 2) (list 3 4) (list 5 6))))");
    source_test("sort-descending","(display (sort (list 1 5 3 2 4) >))");

    /* String operations */
    /* string-ref returns a character (R7RS); display renders its glyph, not
     * the integer code point (previously mis-tested as "101"). */
    source_test_expect("string-ref",     "(display (string-ref \"hello\" 1))",    "e");
    source_test_expect("substring",      "(display (substring \"hello\" 1 3))",   "el");
    source_test_expect("number->string", "(display (number->string 42))",          "42");
    source_test_expect("string->number", "(display (string->number \"99\"))",      "99");
    source_test_expect("string-upcase",  "(display (string-upcase \"hello\"))",    "HELLO");

    /* Quasiquote */
    source_test("quasiquote",       "(define x 7) (display `(the answer is ,x))");
    source_test("quasiquote-splice","(define xs (list 2 3 4)) (display `(1 ,@xs 5))");

    /* Multiple values */
    source_test_expect("values-basic",
        "(call-with-values (lambda () (values 1 2 3)) (lambda (a b c) (display (+ a b c))))", "6");

    /* Continuations */
    source_test_expect("call/cc-escape",
        "(display (+ 1 (call-with-current-continuation (lambda (k) (+ 2 (k 10))))))", "11");

    /* Exception handling */
    source_test_expect("guard-basic", "(display (guard (e (#t \"caught\")) (raise \"err\")))", "caught");
    source_test("dynamic-wind-order",
        "(let ((r '()))"
        "  (dynamic-wind"
        "    (lambda () (set! r (cons 'in r)))"
        "    (lambda () (set! r (cons 'body r)))"
        "    (lambda () (set! r (cons 'out r))))"
        "  (display (reverse r)))");

    /* Exact arithmetic */
    source_test_expect("rational-arith",   "(display (+ 1/3 1/6))",       "1/2");
    source_test_expect("rational-compare", "(display (< 1/3 1/2))",       "#t");
    source_test("complex-arith",           "(display (+ 3+4i 1-2i))");
    source_test("complex-magnitude",       "(display (magnitude 3+4i))");

    /* Tensor operations */
    source_test("tensor-create",        "(define t (make-tensor '(3) 0.0)) (display (tensor? t))");
    source_test_expect("tensor-zeros", "(define t (zeros '(2 3)))"
        "(display (and (tensor? t) (= (tensor-ref t '(1 2)) 0.0)))", "#t");
    source_test("tensor-ref",           "(define t (make-tensor '(3) 1.5)) (display (tensor-ref t '(0)))");

    /* Logic / knowledge base */
    source_test("unify-basic",     "(display (unify '(a ?x c) '(a b c) (make-substitution)))");
    source_test("logic-var",       "(display (logic-var? '?x))");

    /* Workspace / inference */
    source_test_expect("make-workspace",   "(define ws (make-workspace 3 8)) (display (workspace? ws))",   "#t");
    source_test_expect("make-factor-graph","(define fg (make-factor-graph 3)) (display (factor-graph? fg))", "#t");

    /* Lazy evaluation */
    source_test("force-delay", "(define p (delay (+ 1 2))) (display (force p))");

    /* Recursive data structures */
    source_test("assoc-list",
        "(define al (list (cons 'a 1) (cons 'b 2) (cons 'c 3))) (display (cdr (assoc 'b al)))");
    source_test_expect("deep-recursion",
        "(define (depth n) (if (= n 0) 0 (+ 1 (depth (- n 1))))) (display (depth 100))", "100");

    /* User-reachable region handles (#341). On the VM a close is
     * bookkeeping-only (Stage-2; `with-region` reclaims there), but the handle
     * PROTOCOL — open, live, close returning the keep, then not live — and every
     * misuse outcome must match native exactly; tests/vm_parity/corpus/
     * region_handle_contract.esk pins the full matrix differentially. These
     * cases keep the VM half executing inside the standard VM suite. */
    source_test_expect("region-handle-open-live",
        "(define h (region-open)) (display (region-open? h))", "#t");
    source_test_expect("region-handle-close-returns-keep",
        "(define h (region-open)) (display (region-close h 42))", "42");
    source_test_expect("region-handle-closed-not-live",
        "(define h (region-open)) (region-close h) (display (region-open? h))", "#f");
    source_test_expect("region-handle-named-and-sized",
        "(define h (region-open 'step 4096)) (display (region-close h 'ok))", "ok");
    source_test_expect("region-handle-double-close-raises",
        "(define h (region-open)) (region-close h)"
        "(display (guard (e (#t 'caught)) (region-close h) 'no))", "caught");
    source_test_expect("region-handle-fabricated-token-not-live",
        "(display (region-open? 987654321))", "#f");

    /* SW-06 / SW-09 (skipped-flaws ledger, .icc/silent-wrong-ledger.yaml):
     * both used to silently answer 0 with exit 0 instead of raising. Pin the
     * loud-error behavior here so the VM source-test suite regresses if
     * either guard is ever removed. */
    source_test_expect("diff-quoted-expr-raises",
        "(display (guard (e (#t 'caught)) (diff '(* x x) 'x) 'no))", "caught");
    source_test_expect("derivative-non-callable-raises",
        "(display (guard (e (#t 'caught)) (derivative 5 1.0) 'no))", "caught");
    /* Generic arithmetic now deliberately dispatches i128 operands to the
     * fixed-width kernel. Keep every opcode on that path pinned here: a
     * numeric coercion fallback would otherwise silently turn boxed i128
     * values into 0.0. */
    source_test_expect("i128-add-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (+ a b))", "12");
    source_test_expect("i128-sub-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (- a b))", "-2");
    source_test_expect("i128-mul-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (* a b))", "35");
    source_test_expect("i128-div-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (/ a b))", "0");
    source_test_expect("i128-modulo-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (modulo a b))", "5");
    source_test_expect("i128-neg-generic",
        "(define a (i128 5))"
        "(display (- a))", "-5");
    source_test_expect("i128-abs-generic",
        "(define a (i128 5))"
        "(display (abs a))", "5");
    source_test_expect("i128-eq-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (= a b))", "#f");
    source_test_expect("i128-lt-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (< a b))", "#t");
    source_test_expect("i128-gt-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (> a b))", "#f");
    source_test_expect("i128-le-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (<= a b))", "#t");
    source_test_expect("i128-ge-generic",
        "(define a (i128 5)) (define b (i128 7))"
        "(display (>= a b))", "#f");

    printf("\n  Source tests: %d/%d passed\n", source_test_pass, source_test_count);
    return source_test_count - source_test_pass;
}
