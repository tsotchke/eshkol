/*
 * Bignum String Parsing & Display Implementation for Eshkol
 * Split from lib/core/bignum.cpp (v1.4.1 decomposition; zero ABI change).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#include "bignum_internal.h"
#include "eshkol/core/rational.h"
#include "eshkol/core/number_syntax.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cerrno>
#include <string>

extern "C" {

/* ===== String Conversion ===== */

/* ===== String Conversion ===== */
/*
 * One conversion for every native reader of number text: string->number
 * (below) and the runtime reader (runtime_reader_hosted.cpp). The grammar is
 * decided by eshkol_number_syntax_parse (inc/eshkol/core/number_syntax.h), the
 * recognizer the source parser and the bytecode VM also use; this file only
 * turns its canonical parts into tagged values.
 */

/* A canonical INTEGER part: int64 when it fits, else a bignum. */
static bool eshkol_s2n_integer(arena_t* arena, const char* text, eshkol_tagged_value_t* out) {
    char* endptr = nullptr;
    errno = 0;
    long long v = strtoll(text, &endptr, 10);
    if (errno != ERANGE && endptr && *endptr == '\0') {
        *out = eshkol_make_int64((int64_t)v, true);
        return true;
    }
    eshkol_bignum_t* bn = eshkol_bignum_from_string(arena, text, strlen(text));
    if (!bn) return false;
    *out = eshkol_make_ptr((uint64_t)(void*)bn, ESHKOL_VALUE_HEAP_PTR);
    out->flags = ESHKOL_VALUE_EXACT_FLAG;
    return true;
}

/* One canonical part as a tagged real. */
static bool eshkol_s2n_part(arena_t* arena, const eshkol_numsyn_part_t* part,
                            eshkol_tagged_value_t* out) {
    switch (part->kind) {
    case ESHKOL_NUMSYN_ZERO:
        *out = eshkol_make_int64(0, true);
        break;
    case ESHKOL_NUMSYN_INTEGER:
        if (!eshkol_s2n_integer(arena, part->text, out)) return false;
        break;
    case ESHKOL_NUMSYN_RATIONAL: {
        const char* slash = std::strchr(part->text, '/');
        std::string num(part->text, (size_t)(slash - part->text));
        eshkol_tagged_value_t n, d;
        if (!eshkol_s2n_integer(arena, num.c_str(), &n) ||
            !eshkol_s2n_integer(arena, slash + 1, &d)) return false;
        eshkol_rational_make_tagged((void*)arena, &n, &d, out);
        break;
    }
    case ESHKOL_NUMSYN_DECIMAL:
        *out = eshkol_make_double(strtod(part->text, nullptr));
        return true;
    case ESHKOL_NUMSYN_INFNAN: {
        double v = part->text[1] == 'i' ? HUGE_VAL : NAN;
        *out = eshkol_make_double(part->text[0] == '-' ? -v : v);
        return true;
    }
    }
    return true;
}

eshkol_numsyn_status_t eshkol_number_from_syntax(arena_t* arena, const char* text, size_t len,
                                                 int radix, eshkol_tagged_value_t* result) {
    eshkol_numsyn_t syn;
    eshkol_numsyn_status_t st = eshkol_number_syntax_parse(text, len, radix, &syn);
    if (st != ESHKOL_NUMSYN_OK) return st;
    eshkol_tagged_value_t a, b;
    bool ok = eshkol_s2n_part(arena, &syn.part[0], &a);
    if (ok && syn.form != ESHKOL_NUMSYN_REAL) ok = eshkol_s2n_part(arena, &syn.part[1], &b);
    eshkol_number_syntax_free(&syn);
    if (!ok) return ESHKOL_NUMSYN_NO_MEMORY;
    if (syn.form == ESHKOL_NUMSYN_REAL) {
        *result = a;
        return ESHKOL_NUMSYN_OK;
    }
    /* A complex number's parts are inexact (DECIMAL or INFNAN, so doubles);
     * the payload is the one make-rectangular allocates
     * (complex_codegen.cpp packComplexToTagged). */
    double x = a.data.double_val;
    double y = b.data.double_val;
    if (syn.form == ESHKOL_NUMSYN_POLAR) {
        double m = x, t = y;
        x = m * std::cos(t);
        y = m * std::sin(t);
    }
    eshkol_complex_number_t* z = (eshkol_complex_number_t*)arena_allocate(
        arena, eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_USER_NUMBER));
    if (!z) return ESHKOL_NUMSYN_NO_MEMORY;
    z->real = x;
    z->imag = y;
    *result = eshkol_make_complex((uint64_t)(uintptr_t)z);
    return ESHKOL_NUMSYN_OK;
}

/* R7RS 6.2.6: (string->number string [radix]). The radix (2, 8, 10 or 16) is
 * the default a #b/#o/#d/#x prefix overrides. Returns #f for text that is not
 * a number, and for number syntax that has no value (a zero denominator, #e
 * on an infinity, an exact non-real complex). Surrounding blanks are ignored. */
void eshkol_string_to_number_radix_tagged(arena_t* arena, const char* str,
    int64_t radix, eshkol_tagged_value_t* result) {
    eshkol_tagged_value_t false_val = {};
    false_val.type = ESHKOL_VALUE_BOOL;
    if (!result) return;
    *result = false_val;
    if (!str) return;
    const char* start = str;
    while (*start == ' ' || *start == '\t') start++;
    size_t len = strlen(start);
    while (len > 0 && (start[len - 1] == ' ' || start[len - 1] == '\t')) len--;
    if (radix != 2 && radix != 8 && radix != 10 && radix != 16) return;
    eshkol_tagged_value_t value;
    if (eshkol_number_from_syntax(arena, start, len, (int)radix, &value) == ESHKOL_NUMSYN_OK)
        *result = value;
}

/**
 * @brief Parse a string to a tagged number value using the default radix 10.
 *
 * Thin wrapper over eshkol_string_to_number_radix_tagged() with radix 10;
 * #b/#o/#d/#x prefixes are still honored and override the default radix.
 *
 * @param arena Arena to allocate any bignum/rational result from.
 * @param str NUL-terminated string to parse.
 * @param[out] result Tagged value written with the parsed number, or #f on malformed input.
 */
void eshkol_string_to_number_tagged(arena_t* arena, const char* str,
    eshkol_tagged_value_t* result) {
    eshkol_string_to_number_radix_tagged(arena, str, 10, result);
}

/* ===== Display ===== */

/**
 * @brief Write a bignum's decimal representation directly to a file stream.
 *
 * Single-limb values are printed directly via printf. Larger values are
 * converted to decimal digits into a stack buffer; larger values use the
 * arena-backed arbitrary-size formatter.
 *
 * @param a Bignum to print (no-op if NULL).
 * @param file Destination, cast internally to a `FILE*` (no-op if NULL).
 */
void eshkol_bignum_display(const eshkol_bignum_t* a, void* file) {
    if (!a || !file) return;
    FILE* f = (FILE*)file;

    if (eshkol_bignum_is_zero(a)) {
        fprintf(f, "0");
        return;
    }

    if (a->sign) fprintf(f, "-");

    /* For small bignums (1 limb), use direct printf */
    if (a->num_limbs == 1) {
        fprintf(f, "%llu", (unsigned long long)BIGNUM_LIMBS(a)[0]);
        return;
    }

    /* For larger bignums, we need to convert to decimal.
     * Use a simple stack buffer for reasonable sizes. */
    char stack_buf[256];
    size_t max_digits = (size_t)a->num_limbs * 20 + 2;

    if (max_digits <= sizeof(stack_buf)) {
        /* Extract digits into stack buffer */
        /* Working copy of limbs — max 12 limbs when max_digits <= 256 */
        uint64_t work[13];
        memcpy(work, BIGNUM_LIMBS(a), a->num_limbs * sizeof(uint64_t));
        uint32_t work_limbs = a->num_limbs;

        size_t pos = 0;
        while (work_limbs > 0) {
            /* Check if all zero */
            bool all_zero = true;
            for (uint32_t i = 0; i < work_limbs; i++) {
                if (work[i] != 0) { all_zero = false; break; }
            }
            if (all_zero) break;

            /* Divide by 10 */
            __uint128_t rem = 0;
            for (int32_t i = (int32_t)work_limbs - 1; i >= 0; i--) {
                __uint128_t cur = (rem << 64) | work[i];
                work[i] = (uint64_t)(cur / 10);
                rem = cur % 10;
            }
            stack_buf[pos++] = '0' + (char)(uint64_t)rem;

            /* Trim leading zero limbs */
            while (work_limbs > 0 && work[work_limbs - 1] == 0) work_limbs--;
        }

        /* Print digits in reverse */
        for (size_t i = pos; i > 0; i--) {
            fputc(stack_buf[i - 1], f);
        }
    } else {
        /* External representations must remain exact at arbitrary size.  The
         * old placeholder was not a number and made native/VM port output
         * diverge from the exact rational value. */
        char* text = eshkol_bignum_to_string(get_global_arena(), a);
        if (text) fputs(text, f);
    }
}

} /* extern "C" */
