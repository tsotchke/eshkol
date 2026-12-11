/* Embedded VM instances on separate threads compile at the same time: each
 * thread owns one instance and evaluates inputs that define, call and `eval`
 * fresh identifiers, then destroys the instance and starts another. The
 * compiler's process-wide state (its name pool and registries) is shared by
 * every instance, so each answer must still be exactly its own. */
#include <eshkol/backend/vm.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>

enum { THREADS = 4, INSTANCES = 3, INPUTS = 150 };

typedef struct {
    int id;
    int failures;
    char first_failure[256];
} Worker;

static void note(Worker *w, const char *source, const char *out, const char *last) {
    if (w->failures++ == 0)
        snprintf(w->first_failure, sizeof(w->first_failure), "thread %d: %s -> out=%s last=%s",
                 w->id, source, out ? out : "", last ? last : "");
}

static void *work(void *arg) {
    Worker *w = (Worker *)arg;
    char source[256], expected[64];
    for (int round = 0; round < INSTANCES; ++round) {
        EshkolVmInstance *vm = eshkol_vm_create(NULL);
        if (!vm) { note(w, "eshkol_vm_create", NULL, NULL); continue; }
        for (int i = 0; i < INPUTS; ++i) {
            const int k = (w->id * 1000 + round) * 1000 + i;
            snprintf(source, sizeof(source),
                     "(define (thread-name-%d x) (+ x %d)) "
                     "(display (thread-name-%d 1)) "
                     "(display (guard (e (#t \"!\")) (eval 'thread-missing-%d "
                     "(interaction-environment))))",
                     k, k, k, k);
            snprintf(expected, sizeof(expected), "%d!", k + 1);
            char *out = NULL, *err = NULL;
            int rc = eshkol_vm_eval_source(vm, source, &out, &err);
            if (rc != 0 || !out || strcmp(out, expected) != 0)
                note(w, source, out, eshkol_vm_last_error(vm));
            eshkol_vm_free_buffer(out);
            eshkol_vm_free_buffer(err);
        }
        eshkol_vm_destroy(vm);
    }
    return NULL;
}

int main(void) {
    pthread_t threads[THREADS];
    Worker workers[THREADS];
    memset(workers, 0, sizeof(workers));
    for (int t = 0; t < THREADS; ++t) {
        workers[t].id = t;
        if (pthread_create(&threads[t], NULL, work, &workers[t]) != 0) {
            fprintf(stderr, "FAIL: pthread_create\n");
            return 1;
        }
    }
    int failures = 0;
    for (int t = 0; t < THREADS; ++t) {
        pthread_join(threads[t], NULL);
        failures += workers[t].failures;
        if (workers[t].failures) fprintf(stderr, "FAIL: %s\n", workers[t].first_failure);
    }
    if (failures) {
        fprintf(stderr, "FAIL: %d of %d evaluations answered wrongly\n", failures,
                THREADS * INSTANCES * INPUTS);
        return 1;
    }
    printf("PASS: %d threads, %d instances each, %d concurrent compilations answered exactly\n",
           THREADS, INSTANCES, THREADS * INSTANCES * INPUTS);
    return 0;
}
