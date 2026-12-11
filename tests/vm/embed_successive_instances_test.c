/* One embedded instance after another compiles correctly.
 *
 * An instance charges every allocation to itself and frees them all at
 * teardown, while the compiler's own tables -- its interned-name pool, its
 * module registries, its macro registry -- are shared by every VM in the
 * process. Any of those holding storage that a destroyed instance had been
 * charged for leaves the next instance reading freed memory, which is why
 * each round here defines, calls and evaluates fresh identifiers and defines
 * a macro: the names and the transformer are exactly what the shared tables
 * keep. Run with ESHKOL_VM_NAME_POOL_SWEEP_ALWAYS=1 the name pool is swept
 * at every section end as well.
 */
#include <eshkol/backend/vm.h>
#include <stdio.h>
#include <string.h>

enum { ROUNDS = 6, INPUTS = 40 };

static int failures;

static int evaluate(EshkolVmInstance *vm, const char *source, const char *expected) {
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_source(vm, source, &out, &err);
    int ok = rc == 0 && out && strcmp(out, expected) == 0;
    if (!ok && failures++ == 0)
        fprintf(stderr, "FAIL: %s -> rc=%d out=%s last=%s\n", source, rc,
                out ? out : "", eshkol_vm_last_error(vm));
    eshkol_vm_free_buffer(out);
    eshkol_vm_free_buffer(err);
    return ok;
}

int main(void) {
    for (int round = 0; round < ROUNDS; ++round) {
        EshkolVmInstance *vm = eshkol_vm_create(NULL);
        if (!vm) {
            fprintf(stderr, "FAIL: instance %d could not be created\n", round);
            return 1;
        }
        int ok = 1;
        for (int i = 0; ok && i < INPUTS; ++i) {
            char source[256], expected[64];
            const int k = round * INPUTS + i;
            snprintf(source, sizeof(source),
                     "(define (round-%d-name-%d x) (+ x %d)) "
                     "(display (round-%d-name-%d 1)) "
                     "(define round-%d-value-%d \"!\") "
                     "(display (eval 'round-%d-value-%d (interaction-environment)))",
                     round, i, k, round, i, round, i, round, i);
            snprintf(expected, sizeof(expected), "%d!", k + 1);
            ok = evaluate(vm, source, expected);
        }
        if (ok)
            ok = evaluate(vm,
                          "(define-syntax add-two (syntax-rules () ((_ x) (+ x 2)))) "
                          "(display (add-two 5))",
                          "7");
        eshkol_vm_destroy(vm);
        if (!ok) {
            fprintf(stderr, "FAIL: instance %d of %d answered wrongly\n", round, ROUNDS);
            return 1;
        }
    }
    printf("PASS: %d successive embedded instances, %d compilations each\n",
           ROUNDS, INPUTS + 1);
    return 0;
}
