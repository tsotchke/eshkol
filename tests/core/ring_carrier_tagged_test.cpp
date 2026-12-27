/*
 * ring_carrier_tagged_test.cpp — Verifies ADR-0034 tagged-value polymorphic
 * ring dispatch (Z -> Q -> F64 -> DUAL_F64) under both ABI v1 and ABI v2.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/core/ring_carrier_tagged.h>
#include <eshkol/core/rational.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

/* Minimal deterministic bump allocator for standalone testing */
struct TestArena {
    alignas(16) uint8_t buf[16384];
    size_t used = 0;
};

int64_t gcd64(int64_t a, int64_t b) {
    if (a < 0) a = -a;
    if (b < 0) b = -b;
    while (b != 0) {
        int64_t t = a % b;
        a = b;
        b = t;
    }
    return a == 0 ? 1 : a;
}

}  // namespace

extern "C" void* arena_allocate(arena_t* arena, size_t size) {
    auto* ta = reinterpret_cast<TestArena*>(arena);
    const size_t aligned = (size + 15u) & ~size_t(15u);
    if (ta->used + aligned > sizeof(ta->buf)) return nullptr;
    void* p = ta->buf + ta->used;
    ta->used += aligned;
    std::memset(p, 0, aligned);
    return p;
}

extern "C" void* eshkol_rational_create(void* arena, int64_t num, int64_t denom) {
    if (denom == 0) return nullptr;
    if (denom < 0) { num = -num; denom = -denom; }
    const int64_t g = gcd64(num, denom);
    num /= g;
    denom /= g;
    const size_t total = ESHKOL_OBJECT_HEADER_SIZE + sizeof(eshkol_rational_t);
    auto* raw = static_cast<uint8_t*>(arena_allocate(static_cast<arena_t*>(arena), total));
    if (!raw) return nullptr;
    void* payload = raw + ESHKOL_OBJECT_HEADER_SIZE;
    eshkol_stamp_object_header(raw, HEAP_SUBTYPE_RATIONAL, 0, sizeof(eshkol_rational_t));
    auto* r = static_cast<eshkol_rational_t*>(payload);
    r->numerator = num;
    r->denominator = denom;
    r->is_big = 0;
    return payload;
}

static eshkol_tagged_value_t mk_int(int64_t v) {
    eshkol_tagged_value_t t{};
    t.type = ESHKOL_VALUE_INT64;
    t.data.int_val = v;
    return t;
}

static eshkol_tagged_value_t mk_f64(double v) {
    eshkol_tagged_value_t t{};
    t.type = ESHKOL_VALUE_DOUBLE;
    t.data.double_val = v;
    return t;
}

int main() {
    TestArena arena{};
    eshkol_tagged_value_t out{};

    /* 1. Z + Z -> Z */
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_ADD, mk_int(17), mk_int(25), &arena, &out) == ESHKOL_RING_OK,
          "Z + Z ok");
    check(out.type == ESHKOL_VALUE_INT64 && out.data.int_val == 42, "17 + 25 == 42");

    /* 2. Z / Z -> exact Q (1 / 3) */
    eshkol_tagged_value_t third{};
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_DIV, mk_int(1), mk_int(3), &arena, &third) == ESHKOL_RING_OK,
          "1 / 3 -> Q ok");
    check(ESHKOL_GET_BASE_TYPE(third.type) == ESHKOL_VALUE_HEAP_PTR, "1/3 is heap ptr");
    auto* r = reinterpret_cast<eshkol_rational_t*>(third.data.ptr_val);
    check(ESHKOL_GET_SUBTYPE(r) == HEAP_SUBTYPE_RATIONAL && r->numerator == 1 && r->denominator == 3,
          "1/3 exact rational");

    /* 3. Exact Q * Z demotes den==1 back to INT64: (1/3) * 6 == 2 */
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_MUL, third, mk_int(6), &arena, &out) == ESHKOL_RING_OK,
          "(1/3) * 6 ok");
    check(out.type == ESHKOL_VALUE_INT64 && out.data.int_val == 2, "(1/3) * 6 demotes to INT64 2");

    /* 4. Q + F64 -> F64 */
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_ADD, third, mk_f64(0.5), &arena, &out) == ESHKOL_RING_OK,
          "Q + F64 ok");
    check(out.type == ESHKOL_VALUE_DOUBLE && std::fabs(out.data.double_val - (1.0/3.0 + 0.5)) < 1e-12,
          "1/3 + 0.5 == 0.833333333333");

    /* 5. DUAL * DUAL -> DUAL (product rule: (2 + 1*e) * (3 + 5*e) = 6 + 13*e) */
    eshkol_dual_number_t d1{};
    d1.value = 2.0;
    d1.derivative = 1.0;
    eshkol_dual_number_t d2{};
    d2.value = 3.0;
    d2.derivative = 5.0;
    eshkol_tagged_value_t td1{};
    td1.type = ESHKOL_VALUE_DUAL_NUMBER;
    td1.data.ptr_val = reinterpret_cast<uint64_t>(&d1);
    eshkol_tagged_value_t td2{};
    td2.type = ESHKOL_VALUE_DUAL_NUMBER;
    td2.data.ptr_val = reinterpret_cast<uint64_t>(&d2);
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_MUL, td1, td2, &arena, &out) == ESHKOL_RING_OK,
          "DUAL * DUAL ok");
    check(out.type == ESHKOL_VALUE_DUAL_NUMBER, "DUAL * DUAL returns DUAL_NUMBER");
    auto* dout = reinterpret_cast<eshkol_dual_number_t*>(out.data.ptr_val);
    check(std::fabs(dout->value - 6.0) < 1e-12 && std::fabs(dout->derivative - 13.0) < 1e-12,
          "DUAL product rule (6, 13)");

    /* 6. Q + DUAL -> DUAL promotion */
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_MUL, third, td2, &arena, &out) == ESHKOL_RING_OK,
          "Q * DUAL ok");
    auto* qd = reinterpret_cast<eshkol_dual_number_t*>(out.data.ptr_val);
    check(std::fabs(qd->value - 1.0) < 1e-12 && std::fabs(qd->derivative - (5.0 / 3.0)) < 1e-12,
          "(1/3) * (3 + 5e) == (1, 5/3)");

    /* 7. inv(Z) -> Q */
    check(eshkol_ring_tagged_inv(mk_int(5), &arena, &out) == ESHKOL_RING_OK, "inv(5) ok");
    auto* inv5 = reinterpret_cast<eshkol_rational_t*>(out.data.ptr_val);
    check(inv5->numerator == 1 && inv5->denominator == 5, "inv(5) == 1/5");

    /* 8. Division by zero refuses cleanly */
    check(eshkol_ring_tagged_binary(ESHKOL_RING_OP_DIV, mk_int(1), mk_int(0), &arena, &out) == ESHKOL_RING_ERR_ZERO_DIV,
          "1 / 0 returns ESHKOL_RING_ERR_ZERO_DIV");

    std::printf("%s: ring_carrier_tagged_test (abi=%s passed=%d failed=%d)\n",
                g_fail == 0 ? "PASS" : "FAIL",
#if ESHKOL_MEMORY_ABI_V2_ENABLED
                "v2",
#else
                "v1",
#endif
                g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
