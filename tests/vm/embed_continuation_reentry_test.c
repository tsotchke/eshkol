/* A continuation captured by one evaluation is re-entered from a later one.
 *
 * Each eshkol_vm_eval_source() call adds to one program: definitions persist
 * until eshkol_vm_reset(), and a continuation captured in an earlier call
 * resumes that call's remaining forms and then every form evaluated since,
 * exactly as the forms of one source file would run. Definitions made by the
 * calls in between are bindings the re-entry leaves in place, and each one
 * is assigned again when its form is reached.
 */
#include <eshkol/backend/vm.h>
#include <stdio.h>
#include <string.h>

static int failures;

static void evaluate(EshkolVmInstance *vm, const char *source, const char *expected) {
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_source(vm, source, &out, &err);
    if (!(rc == 0 && out && strcmp(out, expected) == 0)) {
        failures++;
        fprintf(stderr, "FAIL: %s\n  rc=%d out=[%s] expected=[%s] last=%s\n", source, rc,
                out ? out : "", expected, eshkol_vm_last_error(vm));
    }
    eshkol_vm_free_buffer(out);
    eshkol_vm_free_buffer(err);
}

static void session(EshkolVmInstance *vm) {
    /* Captured at top level; a counter in a top-level variable. */
    evaluate(vm,
             "(define k #f) (define n 0) "
             "(define v (call/cc (lambda (c) (set! k c) 'first))) "
             "(set! n (+ n 1)) (display (list v n))",
             "(first 1)");
    /* A variable, a procedure and a redefinition, in separate calls. */
    evaluate(vm, "(define later 10)", "");
    evaluate(vm, "(define (f x) (+ x later)) (display (f n))", "11");
    evaluate(vm, "(define later 20) (display (f n))", "21");
    /* Re-entry replays the calls since the capture, then finishes this one. */
    evaluate(vm, "(if (< n 3) (k 'again)) (display (list 'end n later (f 0)))",
             "(again 2)1222(again 3)1323(end 3 20 20)");
    /* The session is intact: bindings, and new definitions after it. */
    evaluate(vm, "(define after (* n 100)) (display (list after (f after) v))",
             "(300 320 again)");

    /* Captured inside a procedure, stored in a data structure. */
    evaluate(vm,
             "(define box (vector #f)) (define m 0) "
             "(define (grab tag) (let ((local (list tag))) "
             "  (cons (call/cc (lambda (c) (vector-set! box 0 c) 'in)) local))) "
             "(define got (grab 'p)) (set! m (+ m 1)) (display (list got m))",
             "((in p) 1)");
    evaluate(vm, "(define step 5) (define (g) (* m step))", "");
    evaluate(vm, "(set! step (+ step 1)) (display (g))", "6");
    evaluate(vm, "(if (< m 3) ((vector-ref box 0) m)) (display (list 'end got m step))",
             "((1 p) 2)12((2 p) 3)18(end (2 p) 3 6)");

    /* A set! made by a later call is not rolled back by re-entry. */
    evaluate(vm,
             "(define cell 0) (define turns 0) (define jump #f) "
             "(define w (call/cc (lambda (c) (set! jump c) 0))) "
             "(set! turns (+ turns 1)) (display (list w turns cell))",
             "(0 1 0)");
    evaluate(vm, "(set! cell (+ cell 100)) (define beside cell)", "");
    evaluate(vm, "(if (< turns 2) (jump 9)) (display (list w turns cell beside))",
             "(9 2 100)(9 2 200 200)");
}

int main(void) {
    EshkolVmInstance *vm = eshkol_vm_create(NULL);
    if (!vm) {
        fprintf(stderr, "FAIL: the instance could not be created\n");
        return 1;
    }
    session(vm);
    /* After a reset the same session runs again from nothing. */
    if (eshkol_vm_reset(vm) != 0) {
        fprintf(stderr, "FAIL: reset\n");
        failures++;
    } else {
        evaluate(vm, "(display (guard (e (#t 'unbound)) (eval 'later (interaction-environment))))",
                 "unbound");
        session(vm);
    }
    eshkol_vm_destroy(vm);
    if (failures) {
        fprintf(stderr, "FAIL: %d evaluation(s) answered wrongly\n", failures);
        return 1;
    }
    printf("PASS: continuations re-entered across evaluations\n");
    return 0;
}
