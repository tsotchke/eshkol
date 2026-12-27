/*
 * ring_carrier_test.c — Native ring-carrier registry & law tests
 * (ADR-0034 v1.4.2).
 */

#include <eshkol/core/ring_carrier.h>
#include <math.h>
#include <stdio.h>

static int g_pass = 0;
static int g_fail = 0;

static void check(const char *name, int cond) {
    if (cond) g_pass++;
    else { g_fail++; fprintf(stderr, "FAIL: %s\n", name); }
}

int main(void) {
    check("carrier-count-5", eshkol_ring_carrier_count() == 5u);
    check("lookup-Q-field", eshkol_ring_lookup(ESHKOL_RING_Q)->is_field == 1);
    check("lookup-Z-not-field", eshkol_ring_lookup(ESHKOL_RING_Z)->is_field == 0);

    /* Exact Q: 1/3 + 1/6 == 1/2, (2/3) / (4/9) == 3/2 */
    eshkol_ring_elem_t q1 = eshkol_ring_make_q(1, 3);
    eshkol_ring_elem_t q2 = eshkol_ring_make_q(1, 6);
    eshkol_ring_elem_t qsum, qdiv;
    check("Q-add", eshkol_ring_binary(ESHKOL_RING_OP_ADD, &q1, &q2, &qsum) == ESHKOL_RING_OK);
    check("Q-add-exact-half", qsum.v.q.num == 1 && qsum.v.q.den == 2);

    eshkol_ring_elem_t q3 = eshkol_ring_make_q(2, 3);
    eshkol_ring_elem_t q4 = eshkol_ring_make_q(4, 9);
    check("Q-div", eshkol_ring_binary(ESHKOL_RING_OP_DIV, &q3, &q4, &qdiv) == ESHKOL_RING_OK);
    check("Q-div-exact-3/2", qdiv.v.q.num == 3 && qdiv.v.q.den == 2);

    /* Exact F_7: 3 * 5 == 1 (mod 7), so 3^-1 == 5 */
    eshkol_ring_elem_t f3 = eshkol_ring_make_fp(3, 7u);
    eshkol_ring_elem_t finv, fprod;
    check("Fp-inv", eshkol_ring_inv(&f3, &finv) == ESHKOL_RING_OK && finv.v.fp == 5);
    check("Fp-mul-inv-is-1",
          eshkol_ring_binary(ESHKOL_RING_OP_MUL, &f3, &finv, &fprod) == ESHKOL_RING_OK &&
          fprod.v.fp == 1);

    /* Z non-unit refusal & carrier mismatch refusal */
    eshkol_ring_elem_t z2 = eshkol_ring_make_z(2);
    eshkol_ring_elem_t tmp;
    check("Z-nonunit-refused", eshkol_ring_inv(&z2, &tmp) == ESHKOL_RING_ERR_NOT_UNIT);
    check("carrier-mismatch-refused",
          eshkol_ring_binary(ESHKOL_RING_OP_ADD, &z2, &q1, &tmp) == ESHKOL_RING_ERR_MISMATCH);

    /* Dual F64[e]/e^2: f(x) = x^3 + 2x at x = 3 -> val = 33, deriv = 29 */
    eshkol_ring_elem_t x = eshkol_ring_make_dual(3.0, 1.0);
    eshkol_ring_elem_t c2 = eshkol_ring_make_dual(2.0, 0.0);
    eshkol_ring_elem_t x2, x3, twox, res;
    check("dual-x2", eshkol_ring_binary(ESHKOL_RING_OP_MUL, &x, &x, &x2) == ESHKOL_RING_OK);
    check("dual-x3", eshkol_ring_binary(ESHKOL_RING_OP_MUL, &x2, &x, &x3) == ESHKOL_RING_OK);
    check("dual-2x", eshkol_ring_binary(ESHKOL_RING_OP_MUL, &c2, &x, &twox) == ESHKOL_RING_OK);
    check("dual-sum", eshkol_ring_binary(ESHKOL_RING_OP_ADD, &x3, &twox, &res) == ESHKOL_RING_OK);
    check("dual-exact-deriv", fabs(res.v.dual.val - 33.0) < 1e-12 &&
                              fabs(res.v.dual.deriv - 29.0) < 1e-12);

    printf("PASS: ring_carrier_test (passed=%d failed=%d)\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
