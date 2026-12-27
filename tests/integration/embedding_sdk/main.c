#include <eshkol/eshkol_ffi.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    eshkol_ffi_context_t* ctx = eshkol_ffi_init();
    if (!ctx) {
        fprintf(stderr, "FAIL: eshkol_ffi_init returned NULL\n");
        return 1;
    }

    /* 1. Evaluate arithmetic expression via in-process JIT */
    eshkol_ffi_value_t sum;
    if (eshkol_ffi_eval(ctx, "(+ 19 23)", &sum) != 0 ||
        eshkol_ffi_to_int64(sum) != 42) {
        fprintf(stderr, "FAIL: (+ 19 23) expected 42, got %lld\n",
                (long long)eshkol_ffi_to_int64(sum));
        eshkol_ffi_shutdown(ctx);
        return 1;
    }

    /* 2. Evaluate exact forward-mode derivative via JIT */
    eshkol_ffi_value_t deriv;
    if (eshkol_ffi_eval(
            ctx, "(derivative (lambda (x) (* x (* x x))) 3.0)", &deriv) != 0) {
        fprintf(stderr, "FAIL: eshkol_ffi_eval derivative failed\n");
        eshkol_ffi_shutdown(ctx);
        return 1;
    }
    double d = eshkol_ffi_to_double(deriv);
    if (fabs(d - 27.0) > 1e-6) {
        fprintf(stderr, "FAIL: d/dx(x^3)@3 expected 27.0, got %f\n", d);
        eshkol_ffi_shutdown(ctx);
        return 1;
    }

    /* 3. Headered string creation and roundtrip (verifies eshkol_ffi_string header fix) */
    eshkol_ffi_value_t s = eshkol_ffi_string(ctx, "eshkol-embedding-sdk-v1.4.1");
    const char* out = eshkol_ffi_to_string(s);
    if (!out || strcmp(out, "eshkol-embedding-sdk-v1.4.1") != 0) {
        fprintf(stderr, "FAIL: string roundtrip mismatch\n");
        eshkol_ffi_shutdown(ctx);
        return 1;
    }

    eshkol_ffi_shutdown(ctx);
    printf("PASS: embedding_sdk_cold_consumer\n");
    return 0;
}
