#include "eshkol/core/unicode.h"

#include <cstdint>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    uint32_t folded[3];
    CHECK(eshkol_unicode_casefold(0x00C4, folded) == 1 && folded[0] == 0x00E4);
    CHECK(eshkol_unicode_simple_foldcase(0x00C4) == 0x00E4);
    CHECK(eshkol_unicode_simple_foldcase(0x00DF) == 0x00DF);
    CHECK(eshkol_unicode_casefold(0x00DF, folded) == 2 &&
           folded[0] == 's' && folded[1] == 's');
    CHECK(eshkol_unicode_simple_foldcase(0x10400) == 0x10428);
    CHECK(eshkol_unicode_simple_foldcase(0x1F600) == 0x1F600);
    CHECK(eshkol_unicode_simple_foldcase(0x1E9E) == 0x00DF);
    CHECK(eshkol_unicode_simple_foldcase(0x1F88) == 0x1F80);
    CHECK(eshkol_unicode_simple_foldcase(0xFB05) == 0xFB06);
    CHECK(eshkol_unicode_decimal_value(0x663) == 3);
    CHECK(eshkol_unicode_decimal_value(0xFF13) == 3);
    CHECK(eshkol_unicode_decimal_value(0xB2) == -1);
    const char strasse[] = "Stra\xC3\x9F" "e";
    const char uppercase[] = "STRASSE";
    CHECK(eshkol_utf8_casefold_compare(strasse, 7, uppercase, 7) == 0);
    const char a_umlaut[] = "\xC3\x84";
    const char a_lower[] = "\xC3\xA4";
    CHECK(eshkol_utf8_casefold_compare(a_umlaut, 2, a_lower, 2) == 0);

    /* Full-range idempotency is the table invariant that protects both
     * expansion-aware comparison and VM/native parity. */
    for (uint32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) continue;
        uint32_t once[3], twice[3];
        const int n = eshkol_unicode_casefold(cp, once);
        int m = 0;
        for (int i = 0; i < n; ++i) {
            uint32_t part[3];
            const int count = eshkol_unicode_casefold(once[i], part);
            CHECK(count >= 1 && count <= 3 - m);
            for (int j = 0; j < count; ++j) twice[m++] = part[j];
        }
        CHECK(m == n);
        for (int i = 0; i < n; ++i) CHECK(twice[i] == once[i]);
    }
    std::puts("PASS: Unicode 16.0.0 casefold table");
    return 0;
}
