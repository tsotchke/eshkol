/* Wave 4B public C11 embedding and eval/AD sanitizer regression.
 * Build with -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined. */
#include "eshkol/backend/vm.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int checks;
#define CHECK(x) do { ++checks; if (!(x)) { \
    fprintf(stderr, "check %d failed at %s:%d: %s\n", checks, __FILE__, __LINE__, #x); \
    return 1; } } while (0)

static int expect_output(EshkolVmInstance* vm, const char* source, const char* expected) {
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_source(vm, source, &out, &err);
    if (rc || !out || strcmp(out, expected) || (err && *err)) {
        fprintf(stderr, "source: %s\nrc=%d out=%s err=%s last=%s\n", source, rc,
                out ? out : "<null>", err ? err : "<null>", eshkol_vm_last_error(vm));
        eshkol_vm_free_buffer(out); eshkol_vm_free_buffer(err);
        return 1;
    }
    eshkol_vm_free_buffer(out); eshkol_vm_free_buffer(err);
    return 0;
}

static int expect_error(EshkolVmInstance* vm, const char* source, const char* fragment) {
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_source(vm, source, &out, &err);
    int found = (err && strstr(err, fragment)) ||
                (out && strstr(out, fragment)) ||
                strstr(eshkol_vm_last_error(vm), fragment);
    if (strstr(fragment, " requires "))
        found = err && strncmp(err, fragment, strlen(fragment)) == 0 &&
                strncmp(eshkol_vm_last_error(vm), fragment,
                        strlen(fragment)) == 0;
    if (rc != -1 || !found)
        fprintf(stderr, "error source: %s\nrc=%d out=%s err=%s last=%s\n", source,
                rc, out ? out : "<null>", err ? err : "<null>", eshkol_vm_last_error(vm));
    eshkol_vm_free_buffer(out); eshkol_vm_free_buffer(err);
    return (rc == -1 && found) ? 0 : 1;
}

static int test_public_api(void) {
    CHECK(eshkol_vm_abi_version() == 1);
    CHECK(eshkol_vm_create(&(EshkolVmConfig){.memory_budget_bytes = 1}) == NULL);
    EshkolVmInstance* a = eshkol_vm_create(NULL);
    EshkolVmInstance* b = eshkol_vm_create(NULL);
    CHECK(a && b && a != b);
    CHECK(!expect_output(a, "(display 12)", "12"));
    CHECK(!expect_output(a, "(define independent 73)", ""));
    CHECK(!expect_output(a, "(display independent)", "73"));
    CHECK(!expect_output(b, "(display 29)", "29"));
    CHECK(eshkol_vm_eval_source(a, NULL, NULL, NULL) == -1);
    CHECK(eshkol_vm_last_error(a)[0]);
    char* merged = NULL;
    CHECK(eshkol_vm_eval_source(a, "(display 1)", &merged, &merged) == -1);
    CHECK(merged == NULL);
    CHECK(eshkol_vm_reset(a) == 0);
    CHECK(!expect_output(a, "(display 12)", "12"));
    eshkol_vm_destroy(a);
    eshkol_vm_destroy(b);
    eshkol_vm_destroy(NULL);
    return 0;
}

static int test_policy(void) {
    EshkolVmHostNatives bad_ops = {.natives = NULL, .native_count = 1};
    EshkolVmConfig invalid = {.host_ops = &bad_ops};
    CHECK(eshkol_vm_create(&invalid) == NULL);

    EshkolVmConfig closed = {.host_ops = &bad_ops, .fail_closed_host = 1};
    EshkolVmInstance* vm = eshkol_vm_create(&closed);
    CHECK(vm);
    CHECK(!expect_output(vm, "(display 5)", "5"));
    CHECK(!expect_error(vm, "(open-input-file \"/tmp/wave4b-forbidden\")",
                        "VM host operation denied"));
    CHECK(!expect_output(vm, "(display 6)", "6"));
    eshkol_vm_destroy(vm);

    EshkolVmConfig bounded = {.max_steps = 1};
    vm = eshkol_vm_create(&bounded);
    CHECK(vm);
    CHECK(!expect_error(vm, "(display 9)", "VM step limit exceeded"));
    eshkol_vm_destroy(vm);
    return 0;
}

static int test_eval_env(void) {
    EshkolVmInstance* vm = eshkol_vm_create(NULL);
    CHECK(vm);
    CHECK(!expect_output(vm, "(display (eval '(+ 2 3)))", "5"));
    CHECK(!expect_output(vm, "(display (eval '(+ 4 5) (interaction-environment)))", "9"));
    CHECK(!expect_output(vm, "(display (eval 17 (environment)))", "17"));
    CHECK(!expect_output(vm, "(display (eval 18 (null-environment)))", "18"));
    CHECK(!expect_output(vm, "(display (eval ''hello (null-environment 7)))", "hello"));
    CHECK(!expect_error(vm, "(eval)", "eval requires 1 to 2 arguments"));
    CHECK(!expect_error(vm, "(eval 1 2 3)", "eval requires 1 to 2 arguments"));
    CHECK(!expect_error(vm, "(eval 1 2)", "eval: expected an environment"));
    CHECK(!expect_error(vm, "(eval 'unbound (null-environment 7))",
                        "eval: unbound identifier"));
    CHECK(!expect_error(vm, "(interaction-environment 1)", "interaction-environment requires 0 to 0 arguments"));
    CHECK(!expect_error(vm, "(environment 1)", "environment requires 0 to 0 arguments"));
    CHECK(!expect_error(vm, "(null-environment 1 2)", "null-environment requires 0 to 1 arguments"));
    eshkol_vm_destroy(vm);
    return 0;
}

static int test_ad(void) {
    EshkolVmInstance* vm = eshkol_vm_create(NULL);
    CHECK(vm);
    CHECK(!expect_output(vm, "(display (dual-number? (make-dual-number 2 1)))", "#t"));
    CHECK(!expect_output(vm, "(display (dual-number? 2))", "#f"));
    CHECK(!expect_output(vm, "(display (dual-primal (make-dual-number 2 1)))", "2.0"));
    CHECK(!expect_output(vm, "(display (dual-tangent (make-dual-number 2 1)))", "1.0"));
    CHECK(!expect_output(vm, "(display (autodiff-forward (lambda (x) (* x x)) 3))", "6"));
    CHECK(!expect_output(vm, "(display (autodiff-reverse (lambda (x) (* x x)) 3))", "6.0"));
    CHECK(!expect_error(vm, "(make-dual-number 1)", "Arity mismatch"));
    CHECK(!expect_error(vm, "(dual-number?)", "Arity mismatch"));
    CHECK(!expect_error(vm, "(autodiff-forward 1)", "Arity mismatch"));
    CHECK(!expect_error(vm, "(autodiff-reverse 1)", "Arity mismatch"));
    eshkol_vm_destroy(vm);
    return 0;
}

static int test_eskb(const char* path) {
    CHECK(eshkol_emit_eskb_embedded("(display 42)", path) == 0);
    FILE* f = fopen(path, "rb"); CHECK(f);
    CHECK(fseek(f, 0, SEEK_END) == 0);
    long length = ftell(f); CHECK(length > 0);
    CHECK(fseek(f, 0, SEEK_SET) == 0);
    uint8_t* bytes = malloc((size_t)length); CHECK(bytes);
    CHECK(fread(bytes, 1, (size_t)length, f) == (size_t)length);
    CHECK(fclose(f) == 0);
    EshkolVmInstance* vm = eshkol_vm_create(NULL); CHECK(vm);
    char *bad_out = NULL, *bad_err = NULL;
    CHECK(eshkol_vm_eval_eskb(vm, (const uint8_t*)"BAD", 3,
                              &bad_out, &bad_err) == -1);
    CHECK(eshkol_vm_last_error(vm)[0]);
    eshkol_vm_free_buffer(bad_out); eshkol_vm_free_buffer(bad_err);
    char *out = NULL, *err = NULL;
    int rc = eshkol_vm_eval_eskb(vm, bytes, (size_t)length, &out, &err);
    if (rc || !out || strcmp(out, "42"))
        fprintf(stderr, "ESKB rc=%d out=%s err=%s last=%s\n", rc,
                out ? out : "<null>", err ? err : "<null>", eshkol_vm_last_error(vm));
    CHECK(rc == 0 && out && strcmp(out, "42") == 0);
    eshkol_vm_free_buffer(out); eshkol_vm_free_buffer(err);
    free(bytes); eshkol_vm_destroy(vm);
    return 0;
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    CHECK(!test_public_api());
    CHECK(!test_policy());
    CHECK(!test_eval_env());
    CHECK(!test_ad());
    CHECK(!test_eskb(argv[1]));
    printf("PASS: wave4b eval/ad embed (%d checks)\n", checks);
    return 0;
}
