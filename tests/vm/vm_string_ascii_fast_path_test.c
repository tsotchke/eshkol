/* Verify the O(1) byte_len == char_len fast path in vm_string.c against the
 * UTF-8 decoder oracle across valid ASCII, invalid high bytes (0x80..0xFF),
 * ASCII <-> multibyte vm_string_set transitions, and substring slices. */
#include "../../lib/backend/vm_string.c"

static int checks = 0;

static int fail(const char* msg, int a, int b) {
    fprintf(stderr, "FAIL: %s (got %d, expected %d)\n", msg, a, b);
    return 1;
}

static int verify_against_oracle(const VmString* s, const char* label) {
    for (int i = 0; i < s->char_len; ++i) {
        int off = vm_utf8_byte_offset(s->data, s->byte_len, i);
        int fast_off = vm_string_byte_offset(s, i);
        if (fast_off != off) return fail(label, fast_off, off);
        int pos = off;
        int oracle_cp = vm_utf8_decode(s->data, s->byte_len, &pos);
        int fast_cp = vm_string_ref(s, i);
        if (fast_cp != oracle_cp) return fail(label, fast_cp, oracle_cp);
        ++checks;
    }
    if (vm_string_byte_offset(s, s->char_len) != s->byte_len)
        return fail("end byte offset", vm_string_byte_offset(s, s->char_len), s->byte_len);
    if (vm_string_byte_offset(s, -1) != -1 ||
        vm_string_byte_offset(s, s->char_len + 1) != -1)
        return fail("oob byte offset", 1, 0);
    if (vm_string_ref(s, -1) != -1 || vm_string_ref(s, s->char_len) != -1)
        return fail("oob ref", 1, 0);
    return 0;
}

int main(void) {
    VmRegionStack rs;
    vm_region_stack_init(&rs);

    /* 1. Every single-byte value 0x00..0xFF has byte_len == char_len == 1.
     *    Bytes >= 0x80 MUST decode to VM_UNICODE_REPLACEMENT, never raw byte. */
    for (int byte = 0; byte < 256; ++byte) {
        char buf[1] = { (char)(unsigned char)byte };
        VmString* s = vm_string_new(&rs, buf, 1);
        if (!s || s->byte_len != 1 || s->char_len != 1)
            return fail("single-byte length", s ? s->char_len : -1, 1);
        int expected = (byte < 0x80) ? byte : VM_UNICODE_REPLACEMENT;
        if (vm_string_ref(s, 0) != expected)
            return fail("single-byte ref", vm_string_ref(s, 0), expected);
        if (verify_against_oracle(s, "single-byte oracle")) return 1;
    }

    /* 2. Mixed valid ASCII + lone invalid high bytes (byte_len == char_len). */
    const unsigned char hi_bytes[] = { 'a', 0x80, 0xC0, 0xFE, 0xFF, 'z' };
    VmString* hi = vm_string_new(&rs, (const char*)hi_bytes, (int)sizeof(hi_bytes));
    if (!hi || hi->byte_len != 6 || hi->char_len != 6)
        return fail("hi_bytes shape", hi ? hi->char_len : -1, 6);
    if (verify_against_oracle(hi, "hi_bytes oracle")) return 1;

    /* 3. Overlong 2-byte sequence (byte_len == char_len == 2, both invalid)
     *    and truncated 3-byte sequence (byte_len == 2, char_len == 1). */
    const unsigned char overlong[] = { 0xC0, 0xAF };
    VmString* ov = vm_string_new(&rs, (const char*)overlong, 2);
    if (!ov || ov->byte_len != 2 || ov->char_len != 2)
        return fail("overlong shape", ov ? ov->char_len : -1, 2);
    if (verify_against_oracle(ov, "overlong oracle")) return 1;

    const unsigned char truncated[] = { 0xE2, 0x82 };
    VmString* tr = vm_string_new(&rs, (const char*)truncated, 2);
    if (!tr || tr->byte_len != 2 || tr->char_len != 1)
        return fail("truncated shape", tr ? tr->char_len : -1, 1);
    if (verify_against_oracle(tr, "truncated oracle")) return 1;

    /* 4. Large pure ASCII string (4096 chars) + substring slices. */
    char big[4096];
    for (int i = 0; i < 4096; ++i) big[i] = (char)('a' + (i % 26));
    VmString* ascii = vm_string_new(&rs, big, 4096);
    if (!ascii || ascii->byte_len != 4096 || ascii->char_len != 4096)
        return fail("ascii 4096 shape", ascii ? ascii->char_len : -1, 4096);
    for (int i = 0; i < 4096; ++i) {
        if (vm_string_ref(ascii, i) != (int)(unsigned char)big[i])
            return fail("ascii 4096 ref", vm_string_ref(ascii, i), big[i]);
        ++checks;
    }
    VmString* sub = vm_string_substring(&rs, ascii, 1000, 1026);
    if (!sub || sub->byte_len != 26 || sub->char_len != 26 ||
        memcmp(sub->data, big + 1000, 26) != 0)
        return fail("ascii substring", sub ? sub->byte_len : -1, 26);

    /* 5. vm_string_set ASCII <-> multibyte transitions and invariant preservation. */
    VmString* base = vm_string_from_cstr(&rs, "abc");
    VmString* s_ascii = vm_string_set(&rs, base, 1, 'X');
    if (!s_ascii || s_ascii->byte_len != 3 || s_ascii->char_len != 3 ||
        strcmp(s_ascii->data, "aXc") != 0)
        return fail("set ascii->ascii", s_ascii ? s_ascii->byte_len : -1, 3);
    if (verify_against_oracle(s_ascii, "set ascii->ascii oracle")) return 1;

    VmString* s_2b = vm_string_set(&rs, base, 1, 0xE9); /* é */
    if (!s_2b || s_2b->byte_len != 4 || s_2b->char_len != 3)
        return fail("set ascii->2b", s_2b ? s_2b->byte_len : -1, 4);
    if (verify_against_oracle(s_2b, "set ascii->2b oracle")) return 1;

    VmString* s_back = vm_string_set(&rs, s_2b, 1, 'b');
    if (!s_back || s_back->byte_len != 3 || s_back->char_len != 3 ||
        strcmp(s_back->data, "abc") != 0)
        return fail("set 2b->ascii", s_back ? s_back->byte_len : -1, 3);
    if (verify_against_oracle(s_back, "set 2b->ascii oracle")) return 1;

    VmString* s_4b = vm_string_set(&rs, base, 1, 0x1F600); /* 😀 */
    if (!s_4b || s_4b->byte_len != 6 || s_4b->char_len != 3)
        return fail("set ascii->4b", s_4b ? s_4b->byte_len : -1, 6);
    if (verify_against_oracle(s_4b, "set ascii->4b oracle")) return 1;

    /* Replace invalid high byte with valid ASCII */
    VmString* hi_fixed = vm_string_set(&rs, hi, 4, '!');
    if (!hi_fixed || hi_fixed->byte_len != 6 || hi_fixed->char_len != 6 ||
        vm_string_ref(hi_fixed, 4) != '!' ||
        vm_string_ref(hi_fixed, 3) != VM_UNICODE_REPLACEMENT)
        return fail("set hi->ascii", hi_fixed ? vm_string_ref(hi_fixed, 4) : -1, '!');
    if (verify_against_oracle(hi_fixed, "set hi->ascii oracle")) return 1;

    /* 6. Mixed 1/2/3/4-byte UTF-8 string and exhaustive substring oracle. */
    const char* multi_utf8 = "a\xC3\xA9\xE7\x8C\xAB\xF0\x9F\x98\x80z";
    VmString* multi = vm_string_from_cstr(&rs, multi_utf8);
    if (!multi || multi->char_len != 5 || multi->byte_len != 11)
        return fail("multi shape", multi ? multi->char_len : -1, 5);
    if (verify_against_oracle(multi, "multi oracle")) return 1;
    for (int st = -1; st <= 6; ++st) {
        for (int en = -1; en <= 6; ++en) {
            VmString* slice = vm_string_substring(&rs, multi, st, en);
            int cs = st < 0 ? 0 : (st > 5 ? 5 : st);
            int ce = en < 0 ? 0 : (en > 5 ? 5 : en);
            int exp_chars = (cs < ce) ? (ce - cs) : 0;
            if (!slice || slice->char_len != exp_chars)
                return fail("multi substring len", slice ? slice->char_len : -1, exp_chars);
            if (verify_against_oracle(slice, "multi substring oracle")) return 1;
        }
    }

    /* 7. Empty string. */
    VmString* empty = vm_string_new(&rs, "", 0);
    if (!empty || empty->byte_len != 0 || empty->char_len != 0)
        return fail("empty shape", empty ? empty->byte_len : -1, 0);
    if (verify_against_oracle(empty, "empty oracle")) return 1;

    vm_region_stack_destroy(&rs);
    printf("PASS: VM string ASCII fast-path and UTF-8 oracle (%d checks)\n", checks);
    return 0;
}
