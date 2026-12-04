/* The host opts into numeric operations independently on each VM instance. */
#include <eshkol/backend/vm.h>
#include <stdio.h>
#include <string.h>

static int evaluate(EshkolVmInstance *vm, const char *source,
                    const char *expected, const char *failure) {
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_source(vm, source, &out, &err);
    const char *last = eshkol_vm_last_error(vm);
    int ok = failure ? rc == -1 && last && strstr(last, failure) != NULL
                     : rc == 0 && out && strcmp(out, expected) == 0;
    if (!ok) fprintf(stderr, "%s: rc=%d out=%s err=%s last=%s\n",
                     source, rc, out ? out : "", err ? err : "", last ? last : "");
    eshkol_vm_free_buffer(out);
    eshkol_vm_free_buffer(err);
    return ok;
}

int main(void) {
    const EshkolVmConfig config = {.memory_budget_bytes = 256u * 1024u * 1024u,
                                   .fail_closed_host = 1};
    EshkolVmInstance *a = eshkol_vm_create(&config);
    EshkolVmInstance *b = eshkol_vm_create(NULL);
    const char *make = "(define plan (sdnc-program \"parity\"))";
    const char *infer = "(display (vector-length (sdnc-run plan (vector 1.0 0.5))))";
    int ok = a && b;
    if (ok) ok = evaluate(a, make, NULL, "host operation denied")
              && eshkol_vm_set_sdnc_work_limit(a, 1) == 0
              && evaluate(a, make, "", NULL)
              && evaluate(a, infer, "256", NULL)
              && evaluate(a, "(begin (sdnc? plan) (sdnc? plan))", NULL, "SDNC work limit")
              && evaluate(a, "(sdnc-improve! plan (vector 1.0) 2 0.001)", NULL, "SDNC work limit")
              && evaluate(a, "(read-file \"unused\")", NULL, "host operation denied")
              && evaluate(b, make, NULL, "host operation denied")
              && eshkol_vm_set_sdnc_work_limit(a, 0) == 0
              && evaluate(a, infer, NULL, "host operation denied")
              && eshkol_vm_set_sdnc_work_limit(b, 1) == 0
              && evaluate(b, make, NULL, "memory budget")
              && eshkol_vm_reset(b) == 0
              && evaluate(b, "(display 42)", "42", NULL)
              && eshkol_vm_set_sdnc_work_limit(NULL, 1) == -1;
    eshkol_vm_destroy(a);
    eshkol_vm_destroy(b);
    if (!ok) return 1;
    puts("PASS: per-instance SDNC inference, accounting, isolation and host policy");
    return 0;
}
