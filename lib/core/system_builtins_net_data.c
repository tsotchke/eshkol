/*
 * system_builtins_net_data.c — Base64, crypto/hash, diff, regex, event-loop,
 * HTTP, LRU, string, KB, mmap, and ONNX builtins (extracted from system_builtins.c).
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include "system_builtins_internal.h"

static const char sys_base64_standard_table[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
static const char sys_base64url_table[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

/** Encode an Eshkol string with the supplied RFC 4648 alphabet.  String
 * headers retain the true byte count, including embedded NUL bytes. */
static eshkol_sysbuiltin_value_t sys_base64_encode_v(
    eshkol_sysbuiltin_value_t data_val, const char table[65], int padded) {
    const char* data = sys_extract_string(data_val);
    if (!data) return sys_make_bool(0);
    int64_t signed_len = eshkol_string_byte_length(data);
    if (signed_len < 0) return sys_make_bool(0);
    size_t len = (size_t)signed_len;
    size_t groups = len / 3;
    size_t rem = len % 3;
    size_t tail = rem ? (padded ? 4 : rem + 1) : 0;
    if (groups > (SIZE_MAX - tail) / 4) return sys_make_bool(0);
    size_t out_len = groups * 4 + tail;
    if (out_len == SIZE_MAX) return sys_make_bool(0);

    char* out = (char*)malloc(out_len + 1);
    if (!out) return sys_make_bool(0);
    size_t pos = 0;
    size_t i = 0;
    for (; i + 2 < len; i += 3) {
        unsigned int n = ((unsigned int)(unsigned char)data[i] << 16) |
                         ((unsigned int)(unsigned char)data[i + 1] << 8) |
                         (unsigned int)(unsigned char)data[i + 2];
        out[pos++] = table[(n >> 18) & 63];
        out[pos++] = table[(n >> 12) & 63];
        out[pos++] = table[(n >> 6) & 63];
        out[pos++] = table[n & 63];
    }
    if (i < len) {
        unsigned int n = (unsigned int)(unsigned char)data[i] << 16;
        int has_second_byte = i + 1 < len;
        if (has_second_byte) n |= (unsigned int)(unsigned char)data[i + 1] << 8;
        out[pos++] = table[(n >> 18) & 63];
        out[pos++] = table[(n >> 12) & 63];
        if (has_second_byte) out[pos++] = table[(n >> 6) & 63];
        if (padded) {
            if (!has_second_byte) out[pos++] = '=';
            out[pos++] = '=';
        }
    }
    out[pos] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string_len(out, pos);
    free(out);
    return result;
}

/** Return the 6-bit value 0-63 of a base64 character @p c, or -1 if it is
 * not in the selected RFC 4648 alphabet. */
static int sys_base64_value(unsigned char c, int url_safe) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (url_safe && c == '-') return 62;
    if (url_safe && c == '_') return 63;
    if (!url_safe && c == '+') return 62;
    if (!url_safe && c == '/') return 63;
    return -1;
}

/** Decode an RFC 4648 string using the selected alphabet.  Trailing padding
 * is optional for compatibility with the existing Scheme helpers; padding in
 * the middle of the input is rejected. */
static eshkol_sysbuiltin_value_t sys_base64_decode_v(
    eshkol_sysbuiltin_value_t data_val, int url_safe) {
    const char* data = sys_extract_string(data_val);
    if (!data) return sys_make_bool(0);
    int64_t signed_len = eshkol_string_byte_length(data);
    if (signed_len < 0) return sys_make_bool(0);
    size_t len = (size_t)signed_len;
    while (len > 0 && data[len - 1] == '=') len--;
    if ((len % 4) == 1) return sys_make_bool(0);

    size_t full_groups = len / 4;
    size_t tail_bytes = ((len % 4) * 6) / 8;
    if (full_groups > (SIZE_MAX - tail_bytes - 1) / 3) return sys_make_bool(0);
    size_t out_cap = full_groups * 3 + tail_bytes + 1;
    char* out = (char*)malloc(out_cap);
    if (!out) return sys_make_bool(0);
    uint32_t acc = 0;
    int bits = 0;
    size_t pos = 0;
    for (size_t i = 0; i < len; i++) {
        int v = sys_base64_value((unsigned char)data[i], url_safe);
        if (v < 0) {
            free(out);
            return sys_make_bool(0);
        }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out[pos++] = (char)((acc >> bits) & 0xFF);
        }
    }
    out[pos] = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string_len(out, pos);
    free(out);
    return result;
}

/** Implements `(base64-encode-string data)` using RFC 4648's standard
 * `A-Za-z0-9+/` alphabet and required `=` padding. */
static eshkol_sysbuiltin_value_t eshkol_builtin_base64_encode_string_v(eshkol_sysbuiltin_value_t data_val) {
    return sys_base64_encode_v(data_val, sys_base64_standard_table, 1);
}

/** Implements `(base64-decode-string data)` for standard RFC 4648 base64. */
static eshkol_sysbuiltin_value_t eshkol_builtin_base64_decode_string_v(eshkol_sysbuiltin_value_t data_val) {
    return sys_base64_decode_v(data_val, 0);
}

/** Implements `(base64url-encode data)`: RFC 4648 section 5, without
 * padding. */
static eshkol_sysbuiltin_value_t eshkol_builtin_base64url_encode_v(eshkol_sysbuiltin_value_t data_val) {
    return sys_base64_encode_v(data_val, sys_base64url_table, 0);
}

/** Implements `(base64url-decode data)`, accepting optional trailing `=`
 * padding for compatibility. */
static eshkol_sysbuiltin_value_t eshkol_builtin_base64url_decode_v(eshkol_sysbuiltin_value_t data_val) {
    return sys_base64_decode_v(data_val, 1);
}

/** Fill @p out with @p len cryptographically-random bytes from /dev/urandom,
 *  falling back to rand() seeded from time/address if that is unavailable.
 *  Returns 1. */
/* The bytes behind `(uuid-v4)` and every other value whose worth rests on
 * being unguessable. They come from the operating system's cryptographic
 * source on every platform (SecRandomCopyBytes, BCryptGenRandom, RAND_bytes,
 * /dev/urandom) and from nowhere else: when that source cannot be read the
 * answer is a refusal, not a value a clock could have produced. The seeded
 * generator behind `(random)` stays what it is — a reproducible stream for
 * simulation and replay — and has no part in this path. */
static int sys_random_bytes(unsigned char* out, size_t len) {
    if (!out || len == 0) return 0;
#if defined(__EMSCRIPTEN__)
    /* A browser bundle without the native core CSPRNG refuses rather than
     * substituting a stream a clock could have produced. */
    return 0;
#else
    return eshkol_random_bytes((char*)out, len) == 0;
#endif
}

/** Implements `(uuid-v4)`: generates a random RFC 4122 version-4 UUID (with
 *  the version/variant bits set) and returns it as a canonical hyphenated
 *  string. */
static eshkol_sysbuiltin_value_t eshkol_builtin_uuid_v4_v(void) {
    unsigned char bytes[16];
    if (!sys_random_bytes(bytes, sizeof(bytes))) return sys_make_bool(0);
    bytes[6] = (bytes[6] & 0x0F) | 0x40;
    bytes[8] = (bytes[8] & 0x3F) | 0x80;
    char buf[37];
    snprintf(buf, sizeof(buf),
             "%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x",
             bytes[0], bytes[1], bytes[2], bytes[3],
             bytes[4], bytes[5], bytes[6], bytes[7],
             bytes[8], bytes[9], bytes[10], bytes[11],
             bytes[12], bytes[13], bytes[14], bytes[15]);
    return sys_make_string(buf);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_constant_time_equal_v(
    eshkol_sysbuiltin_value_t a_val,
    eshkol_sysbuiltin_value_t b_val) {
    const char* a = sys_extract_string(a_val);
    const char* b = sys_extract_string(b_val);
    if (!a || !b) return sys_make_bool(0);
    size_t a_len = strlen(a);
    size_t b_len = strlen(b);
    size_t max_len = a_len > b_len ? a_len : b_len;
    volatile unsigned char diff = (unsigned char)(a_len ^ b_len);
    for (size_t i = 0; i < max_len; i++) {
        unsigned char ac = i < a_len ? (unsigned char)a[i] : 0;
        unsigned char bc = i < b_len ? (unsigned char)b[i] : 0;
        diff |= (unsigned char)(ac ^ bc);
    }
    return sys_make_bool(diff == 0);
}

#include "sha256_internal.h"

static eshkol_sysbuiltin_value_t eshkol_builtin_sha256_file_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_bool(0);
    if (!sys_require_capability("file-read")) return sys_make_bool(0);
    FILE* f = fopen(path, "rb");
    if (!f) return sys_make_bool(0);
    SysSha256 ctx;
    sys_sha256_init(&ctx);
    unsigned char buf[65536];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0)
        sys_sha256_update(&ctx, buf, n);
    int ok = !ferror(f);
    fclose(f);
    if (!ok) return sys_make_bool(0);
    unsigned char digest[32];
    sys_sha256_final(&ctx, digest);
    static const char hex[] = "0123456789abcdef";
    char out[65];
    for (int i = 0; i < 32; i++) {
        out[i * 2] = hex[(digest[i] >> 4) & 0x0F];
        out[i * 2 + 1] = hex[digest[i] & 0x0F];
    }
    out[64] = '\0';
    return sys_make_string(out);
}

typedef struct {
    int active;
    void* regex;
} eshkol_sys_regex_handle_t;

static eshkol_sys_regex_handle_t g_sys_regex_handles[32];

static eshkol_sysbuiltin_value_t eshkol_builtin_regex_compile_v(eshkol_sysbuiltin_value_t pattern_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    const char* pattern = sys_extract_string(pattern_val);
    if (!pattern) return sys_make_bool(0);
    int slot = -1;
    for (int i = 1; i < (int)(sizeof(g_sys_regex_handles) / sizeof(g_sys_regex_handles[0])); ++i) {
        if (!g_sys_regex_handles[i].active) {
            slot = i;
            break;
        }
    }
    if (slot < 0) return sys_make_bool(0);
    regex_t* re = (regex_t*)calloc(1, sizeof(regex_t));
    if (!re) return sys_make_bool(0);
    if (regcomp(re, pattern, REG_EXTENDED) != 0) {
        free(re);
        return sys_make_bool(0);
    }
    g_sys_regex_handles[slot].active = 1;
    g_sys_regex_handles[slot].regex = re;
    return sys_make_int64((int64_t)slot);
#else
    (void)pattern_val;
    return sys_make_bool(0);
#endif
}

static void* sys_regex_get(eshkol_sysbuiltin_value_t handle_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int handle = (int)sys_extract_int64(handle_val);
    if (handle <= 0 || handle >= (int)(sizeof(g_sys_regex_handles) / sizeof(g_sys_regex_handles[0])) ||
        !g_sys_regex_handles[handle].active)
        return NULL;
    return g_sys_regex_handles[handle].regex;
#else
    (void)handle_val;
    return NULL;
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_regex_free_v(eshkol_sysbuiltin_value_t handle_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int handle = (int)sys_extract_int64(handle_val);
    if (handle <= 0 || handle >= (int)(sizeof(g_sys_regex_handles) / sizeof(g_sys_regex_handles[0])) ||
        !g_sys_regex_handles[handle].active)
        return sys_make_bool(0);
    regex_t* re = (regex_t*)g_sys_regex_handles[handle].regex;
    if (re) {
        regfree(re);
        free(re);
    }
    memset(&g_sys_regex_handles[handle], 0, sizeof(g_sys_regex_handles[handle]));
    return sys_make_bool(1);
#else
    (void)handle_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_regex_match_v(eshkol_sysbuiltin_value_t handle_val,
                                                               eshkol_sysbuiltin_value_t subject_val,
                                                               int boolean_only) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    regex_t* re = (regex_t*)sys_regex_get(handle_val);
    const char* subject = sys_extract_string(subject_val);
    if (!re || !subject) return sys_make_bool(0);
    regmatch_t m[1];
    int rc = regexec(re, subject, 1, m, 0);
    if (rc != 0 || m[0].rm_so < 0) return sys_make_bool(0);
    if (boolean_only) return sys_make_bool(1);
    return sys_make_string_len(subject + m[0].rm_so, (size_t)(m[0].rm_eo - m[0].rm_so));
#else
    (void)handle_val; (void)subject_val; (void)boolean_only;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_regex_match_groups_v(eshkol_sysbuiltin_value_t handle_val,
                                                                      eshkol_sysbuiltin_value_t subject_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    regex_t* re = (regex_t*)sys_regex_get(handle_val);
    const char* subject = sys_extract_string(subject_val);
    if (!re || !subject) return sys_make_bool(0);
    size_t nmatch = re->re_nsub + 1;
    if (nmatch > 32) nmatch = 32;
    regmatch_t matches[32];
    int rc = regexec(re, subject, nmatch, matches, 0);
    if (rc != 0 || matches[0].rm_so < 0) return sys_make_bool(0);

    eshkol_sysbuiltin_value_t groups = sys_make_null();
    for (size_t i = nmatch; i > 1; --i) {
        regmatch_t m = matches[i - 1];
        eshkol_sysbuiltin_value_t item = (m.rm_so >= 0)
            ? sys_make_string_len(subject + m.rm_so, (size_t)(m.rm_eo - m.rm_so))
            : sys_make_string("");
        groups = sys_make_pair(item, groups);
    }

    eshkol_sysbuiltin_value_t result = sys_make_null();
    result = sys_make_pair(sys_alist_entry("end", sys_make_int64((int64_t)matches[0].rm_eo)), result);
    result = sys_make_pair(sys_alist_entry("start", sys_make_int64((int64_t)matches[0].rm_so)), result);
    result = sys_make_pair(sys_alist_entry("groups", groups), result);
    result = sys_make_pair(sys_alist_entry("full",
                          sys_make_string_len(subject + matches[0].rm_so,
                                              (size_t)(matches[0].rm_eo - matches[0].rm_so))), result);
    return result;
#else
    (void)handle_val; (void)subject_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_regex_split_v(eshkol_sysbuiltin_value_t handle_val,
                                                               eshkol_sysbuiltin_value_t subject_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    regex_t* re = (regex_t*)sys_regex_get(handle_val);
    const char* subject = sys_extract_string(subject_val);
    if (!re || !subject) return sys_make_bool(0);
    int subject_len = (int)strlen(subject);
    int offset = 0;
    int parts = 0;
    eshkol_sysbuiltin_value_t rev = sys_make_null();
    while (offset <= subject_len && parts < 1024) {
        regmatch_t m[1];
        int rc = regexec(re, subject + offset, 1, m, 0);
        if (rc != 0 || m[0].rm_so < 0) break;
        int start = offset + (int)m[0].rm_so;
        int end = offset + (int)m[0].rm_eo;
        rev = sys_make_pair(sys_make_string_len(subject + offset, (size_t)(start - offset)), rev);
        parts++;
        if (end <= offset) break;
        offset = end;
    }
    rev = sys_make_pair(sys_make_string_len(subject + offset, (size_t)(subject_len - offset)), rev);
    eshkol_sysbuiltin_value_t out = sys_make_null();
    while (rev.type == SYS_TYPE_HEAP_PTR && rev.flags == 0x00 && rev.data != 0) {
        eshkol_sysbuiltin_value_t car;
        eshkol_sysbuiltin_value_t cdr;
        memcpy(&car, (void*)(uintptr_t)rev.data, sizeof(car));
        memcpy(&cdr, (char*)(uintptr_t)rev.data + sizeof(car), sizeof(cdr));
        out = sys_make_pair(car, out);
        rev = cdr;
    }
    return out;
#else
    (void)handle_val; (void)subject_val;
    return sys_make_bool(0);
#endif
}

typedef struct {
    const char* data;
    int len;
} SysLineSlice;

static int sys_split_lines(const char* s, SysLineSlice* out, int cap) {
    if (!s || !out || cap <= 0) return -1;
    int len = (int)strlen(s);
    int count = 0;
    int start = 0;
    for (int i = 0; i <= len; i++) {
        if (i == len || s[i] == '\n') {
            if (count >= cap) return -1;
            out[count].data = s + start;
            out[count].len = i - start;
            count++;
            start = i + 1;
        }
    }
    return count;
}

static int sys_line_equal(SysLineSlice a, SysLineSlice b) {
    return a.len == b.len && (a.len == 0 || memcmp(a.data, b.data, (size_t)a.len) == 0);
}

static eshkol_sysbuiltin_value_t sys_prefixed_line_value(char prefix, SysLineSlice line) {
    char* buf = (char*)malloc((size_t)line.len + 2);
    if (!buf) return sys_make_bool(0);
    buf[0] = prefix;
    if (line.len > 0) memcpy(buf + 1, line.data, (size_t)line.len);
    buf[line.len + 1] = '\0';
    eshkol_sysbuiltin_value_t out = sys_make_string_len(buf, (size_t)line.len + 1);
    free(buf);
    return out;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_diff_lines_v(eshkol_sysbuiltin_value_t old_val,
                                                              eshkol_sysbuiltin_value_t new_val) {
    enum { MAX_LINES = 256 };
    const char* old_s = sys_extract_string(old_val);
    const char* new_s = sys_extract_string(new_val);
    if (!old_s || !new_s) return sys_make_bool(0);
    SysLineSlice old_lines[MAX_LINES], new_lines[MAX_LINES];
    int n_old = sys_split_lines(old_s, old_lines, MAX_LINES);
    int n_new = sys_split_lines(new_s, new_lines, MAX_LINES);
    if (n_old < 0 || n_new < 0) return sys_make_bool(0);
    int cols = n_new + 1;
    int* dp = (int*)calloc((size_t)(n_old + 1) * (size_t)(n_new + 1), sizeof(int));
    if (!dp) return sys_make_bool(0);
    for (int i = 1; i <= n_old; i++) {
        for (int j = 1; j <= n_new; j++) {
            if (sys_line_equal(old_lines[i - 1], new_lines[j - 1]))
                dp[i * cols + j] = dp[(i - 1) * cols + (j - 1)] + 1;
            else {
                int a = dp[(i - 1) * cols + j];
                int b = dp[i * cols + (j - 1)];
                dp[i * cols + j] = a > b ? a : b;
            }
        }
    }
    int i = n_old, j = n_new;
    eshkol_sysbuiltin_value_t out = sys_make_null();
    while (i > 0 || j > 0) {
        if (i > 0 && j > 0 && sys_line_equal(old_lines[i - 1], new_lines[j - 1])) {
            out = sys_make_pair(sys_prefixed_line_value('=', old_lines[i - 1]), out);
            i--; j--;
        } else if (j > 0 && (i == 0 || dp[i * cols + (j - 1)] >= dp[(i - 1) * cols + j])) {
            out = sys_make_pair(sys_prefixed_line_value('+', new_lines[j - 1]), out);
            j--;
        } else {
            out = sys_make_pair(sys_prefixed_line_value('-', old_lines[i - 1]), out);
            i--;
        }
    }
    free(dp);
    return out;
}

static int sys_fuzzy_score(const char* pattern, const char* candidate) {
    if (!pattern || !candidate) return -1;
    if (!*pattern) return 0;
    int score = 0, pi = 0, last = -2;
    for (int ci = 0; candidate[ci] && pattern[pi]; ci++) {
        if (tolower((unsigned char)pattern[pi]) != tolower((unsigned char)candidate[ci]))
            continue;
        score += 10;
        if (ci == last + 1) score += 5;
        if (ci == 0 || candidate[ci - 1] == '-' || candidate[ci - 1] == '_' ||
            candidate[ci - 1] == ' ' || candidate[ci - 1] == '/' ||
            (islower((unsigned char)candidate[ci - 1]) && isupper((unsigned char)candidate[ci])))
            score += 3;
        score -= ci - last - 1;
        last = ci;
        pi++;
    }
    return pattern[pi] ? -1 : score;
}

typedef struct {
    int score;
    eshkol_sysbuiltin_value_t candidate;
} SysFuzzyResult;

static int sys_fuzzy_result_cmp(const void* a, const void* b) {
    const SysFuzzyResult* ra = (const SysFuzzyResult*)a;
    const SysFuzzyResult* rb = (const SysFuzzyResult*)b;
    return rb->score - ra->score;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_fuzzy_match_v(eshkol_sysbuiltin_value_t pattern_val,
                                                               eshkol_sysbuiltin_value_t candidates_val,
                                                               eshkol_sysbuiltin_value_t key_fn_val,
                                                               eshkol_sysbuiltin_value_t max_val) {
    (void)key_fn_val;
    const char* pattern = sys_extract_string(pattern_val);
    int64_t max_results = sys_extract_int64(max_val);
    if (!pattern || max_results <= 0) return sys_make_null();
    SysFuzzyResult results[1024];
    int n = 0;
    eshkol_sysbuiltin_value_t cur = candidates_val;
    while (cur.type == SYS_TYPE_HEAP_PTR && cur.flags == 0x00 && cur.data != 0 &&
           n < (int)(sizeof(results) / sizeof(results[0]))) {
        eshkol_sysbuiltin_value_t car, cdr;
        memcpy(&car, (void*)(uintptr_t)cur.data, sizeof(car));
        memcpy(&cdr, (char*)(uintptr_t)cur.data + sizeof(car), sizeof(cdr));
        const char* candidate = sys_extract_string(car);
        if (candidate) {
            int score = sys_fuzzy_score(pattern, candidate);
            if (score >= 0) {
                results[n].score = score;
                results[n].candidate = car;
                n++;
            }
        }
        cur = cdr;
    }
    qsort(results, (size_t)n, sizeof(results[0]), sys_fuzzy_result_cmp);
    if (max_results > n) max_results = n;
    eshkol_sysbuiltin_value_t out = sys_make_null();
    for (int i = (int)max_results - 1; i >= 0; i--) {
        eshkol_sysbuiltin_value_t entry = sys_make_pair(sys_make_int64((int64_t)results[i].score),
                                                        results[i].candidate);
        out = sys_make_pair(entry, out);
    }
    return out;
}

typedef struct {
    int major;
    int minor;
    int patch;
    char prerelease[128];
    char build[128];
} SysSemver;

static int sys_parse_uint_component(const char** p, int* out) {
    if (!p || !*p || !isdigit((unsigned char)**p)) return 0;
    int value = 0;
    while (isdigit((unsigned char)**p)) {
        value = value * 10 + (**p - '0');
        (*p)++;
    }
    *out = value;
    return 1;
}

static int sys_semver_parse_cstr(const char* s, SysSemver* out) {
    if (!s || !out) return 0;
    memset(out, 0, sizeof(*out));
    const char* p = s;
    if (*p == 'v' || *p == 'V') p++;
    if (!sys_parse_uint_component(&p, &out->major) || *p++ != '.') return 0;
    if (!sys_parse_uint_component(&p, &out->minor) || *p++ != '.') return 0;
    if (!sys_parse_uint_component(&p, &out->patch)) return 0;
    if (*p == '-') {
        p++;
        int n = 0;
        while (*p && *p != '+' && n < (int)sizeof(out->prerelease) - 1)
            out->prerelease[n++] = *p++;
        out->prerelease[n] = '\0';
        if (n == 0) return 0;
    }
    if (*p == '+') {
        p++;
        int n = 0;
        while (*p && n < (int)sizeof(out->build) - 1)
            out->build[n++] = *p++;
        out->build[n] = '\0';
        if (n == 0) return 0;
    }
    return *p == '\0';
}

static int sys_semver_identifier_numeric(const char* s, int len) {
    if (len <= 0) return 0;
    for (int i = 0; i < len; i++)
        if (!isdigit((unsigned char)s[i])) return 0;
    return 1;
}

static int sys_semver_compare_prerelease(const char* a, const char* b) {
    if (!a[0] && !b[0]) return 0;
    if (!a[0]) return 1;
    if (!b[0]) return -1;
    const char* pa = a;
    const char* pb = b;
    while (*pa || *pb) {
        const char* ea = strchr(pa, '.');
        const char* eb = strchr(pb, '.');
        int la = ea ? (int)(ea - pa) : (int)strlen(pa);
        int lb = eb ? (int)(eb - pb) : (int)strlen(pb);
        int na = sys_semver_identifier_numeric(pa, la);
        int nb = sys_semver_identifier_numeric(pb, lb);
        if (na && nb) {
            long va = 0, vb = 0;
            for (int i = 0; i < la; i++) va = va * 10 + (pa[i] - '0');
            for (int i = 0; i < lb; i++) vb = vb * 10 + (pb[i] - '0');
            if (va != vb) return va < vb ? -1 : 1;
        } else if (na != nb) {
            return na ? -1 : 1;
        } else {
            int cmp = strncmp(pa, pb, (size_t)(la < lb ? la : lb));
            if (cmp != 0) return cmp < 0 ? -1 : 1;
            if (la != lb) return la < lb ? -1 : 1;
        }
        pa = ea ? ea + 1 : pa + la;
        pb = eb ? eb + 1 : pb + lb;
    }
    return 0;
}

static int sys_semver_compare_structs(const SysSemver* a, const SysSemver* b) {
    if (a->major != b->major) return a->major < b->major ? -1 : 1;
    if (a->minor != b->minor) return a->minor < b->minor ? -1 : 1;
    if (a->patch != b->patch) return a->patch < b->patch ? -1 : 1;
    return sys_semver_compare_prerelease(a->prerelease, b->prerelease);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_semver_parse_v(eshkol_sysbuiltin_value_t str_val) {
    SysSemver v;
    const char* s = sys_extract_string(str_val);
    if (!s || !sys_semver_parse_cstr(s, &v)) return sys_make_bool(0);
    eshkol_sysbuiltin_value_t result = sys_make_null();
    result = sys_make_pair(sys_alist_entry("build", sys_make_string(v.build)), result);
    result = sys_make_pair(sys_alist_entry("prerelease", sys_make_string(v.prerelease)), result);
    result = sys_make_pair(sys_alist_entry("patch", sys_make_int64((int64_t)v.patch)), result);
    result = sys_make_pair(sys_alist_entry("minor", sys_make_int64((int64_t)v.minor)), result);
    result = sys_make_pair(sys_alist_entry("major", sys_make_int64((int64_t)v.major)), result);
    return result;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_semver_compare_v(eshkol_sysbuiltin_value_t a_val,
                                                                  eshkol_sysbuiltin_value_t b_val) {
    SysSemver a, b;
    const char* as = sys_extract_string(a_val);
    const char* bs = sys_extract_string(b_val);
    if (!as || !bs || !sys_semver_parse_cstr(as, &a) || !sys_semver_parse_cstr(bs, &b))
        return sys_make_bool(0);
    int cmp = sys_semver_compare_structs(&a, &b);
    return sys_make_int64((int64_t)(cmp < 0 ? -1 : cmp > 0 ? 1 : 0));
}

static int sys_semver_satisfies_range(const SysSemver* version, const char* range) {
    while (*range && isspace((unsigned char)*range)) range++;
    char op[3] = "";
    if ((range[0] == '>' || range[0] == '<' || range[0] == '=') && range[1] == '=') {
        op[0] = range[0]; op[1] = '='; range += 2;
    } else if (*range == '>' || *range == '<' || *range == '=') {
        op[0] = *range++;
    } else if (*range == '^' || *range == '~') {
        op[0] = *range++;
    }
    while (*range && isspace((unsigned char)*range)) range++;
    SysSemver target;
    if (!sys_semver_parse_cstr(range, &target)) return 0;
    int cmp = sys_semver_compare_structs(version, &target);
    if (!op[0] || op[0] == '=') return cmp == 0;
    if (strcmp(op, ">=") == 0) return cmp >= 0;
    if (strcmp(op, "<=") == 0) return cmp <= 0;
    if (strcmp(op, ">") == 0) return cmp > 0;
    if (strcmp(op, "<") == 0) return cmp < 0;
    if (op[0] == '^') {
        SysSemver upper = target;
        upper.major++; upper.minor = 0; upper.patch = 0; upper.prerelease[0] = '\0';
        return cmp >= 0 && sys_semver_compare_structs(version, &upper) < 0;
    }
    if (op[0] == '~') {
        SysSemver upper = target;
        upper.minor++; upper.patch = 0; upper.prerelease[0] = '\0';
        return cmp >= 0 && sys_semver_compare_structs(version, &upper) < 0;
    }
    return 0;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_semver_satisfies_v(eshkol_sysbuiltin_value_t version_val,
                                                                    eshkol_sysbuiltin_value_t range_val) {
    SysSemver version;
    const char* vs = sys_extract_string(version_val);
    const char* range = sys_extract_string(range_val);
    if (!vs || !range || !sys_semver_parse_cstr(vs, &version)) return sys_make_bool(0);
    return sys_make_bool(sys_semver_satisfies_range(&version, range));
}

typedef struct {
    int active;
    int fd;
    int len;
    char buffer[4096];
} SysLineReader;

static SysLineReader g_sys_line_readers[32];

/*
 * ESH-0011 extended make-pipe / fd-write / fd-close to Windows.
 *
 * These three previously returned #f on Windows, which left the platform with
 * no descriptor source at all — and therefore no way to run the event-loop
 * acceptance test on the required windows-* CI lanes. `_pipe()` is the CRT's
 * anonymous-pipe primitive and yields ordinary CRT file descriptors, which is
 * exactly what lib/core/event_loop_iocp.c classifies and watches.
 *
 * The flags match lib/agent/c/agent_poll.c's eshkol_make_pipe(), which has
 * used this call on Windows since v1.2: _O_BINARY so no CRLF translation
 * corrupts the byte stream, _O_NOINHERIT so a descriptor does not leak into a
 * spawned child. Keep the two in agreement.
 */
static eshkol_sysbuiltin_value_t eshkol_builtin_make_pipe_v(void) {
#if defined(ESHKOL_VM_WASM)
    return sys_make_bool(0);
#elif defined(_WIN32)
    int fds[2];
    if (_pipe(fds, 65536, _O_BINARY | _O_NOINHERIT) != 0) return sys_make_bool(0);
    return sys_make_pair(sys_make_int64((int64_t)fds[0]), sys_make_int64((int64_t)fds[1]));
#else
    int fds[2];
    if (pipe(fds) != 0) return sys_make_bool(0);
    return sys_make_pair(sys_make_int64((int64_t)fds[0]), sys_make_int64((int64_t)fds[1]));
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_fd_write_v(eshkol_sysbuiltin_value_t fd_val,
                                                            eshkol_sysbuiltin_value_t data_val) {
#if defined(ESHKOL_VM_WASM)
    (void)fd_val; (void)data_val;
    return sys_make_bool(0);
#else
    int fd = (int)sys_extract_int64(fd_val);
    const char* data = sys_extract_string(data_val);
    if (fd < 0 || !data) return sys_make_bool(0);
#if defined(_WIN32)
    /* _write returns int and takes an unsigned count; see the ESH-0011 note
     * above make-pipe for why the Windows path exists at all. */
    int n = _write(fd, data, (unsigned int)strlen(data));
#else
    ssize_t n = write(fd, data, strlen(data));
#endif
    return n >= 0 ? sys_make_int64((int64_t)n) : sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_make_line_reader_v(eshkol_sysbuiltin_value_t fd_val,
                                                                    eshkol_sysbuiltin_value_t callback_val) {
    (void)callback_val;
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int fd = (int)sys_extract_int64(fd_val);
    if (fd < 0) return sys_make_bool(0);
    for (int i = 1; i < (int)(sizeof(g_sys_line_readers) / sizeof(g_sys_line_readers[0])); ++i) {
        if (g_sys_line_readers[i].active) continue;
        g_sys_line_readers[i].active = 1;
        g_sys_line_readers[i].fd = fd;
        g_sys_line_readers[i].len = 0;
        return sys_make_int64((int64_t)i);
    }
    return sys_make_bool(0);
#else
    (void)fd_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_line_reader_poll_v(eshkol_sysbuiltin_value_t handle_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int handle = (int)sys_extract_int64(handle_val);
    if (handle <= 0 || handle >= (int)(sizeof(g_sys_line_readers) / sizeof(g_sys_line_readers[0])) ||
        !g_sys_line_readers[handle].active)
        return sys_make_bool(0);
    int len = g_sys_line_readers[handle].len;
    for (int i = 0; i < len; ++i) {
        if (g_sys_line_readers[handle].buffer[i] == '\n') {
            eshkol_sysbuiltin_value_t line = sys_make_string_len(g_sys_line_readers[handle].buffer, (size_t)i);
            int remaining = len - i - 1;
            if (remaining > 0)
                memmove(g_sys_line_readers[handle].buffer,
                        g_sys_line_readers[handle].buffer + i + 1,
                        (size_t)remaining);
            g_sys_line_readers[handle].len = remaining;
            return line;
        }
    }

    int fd = g_sys_line_readers[handle].fd;
    int old_flags = fcntl(fd, F_GETFL, 0);
    if (old_flags < 0) return sys_make_bool(0);
    if (fcntl(fd, F_SETFL, old_flags | O_NONBLOCK) != 0) return sys_make_bool(0);
    char chunk[512];
    ssize_t n = read(fd, chunk, sizeof(chunk));
    (void)fcntl(fd, F_SETFL, old_flags);
    if (n <= 0) return sys_make_bool(0);
    int space = (int)sizeof(g_sys_line_readers[handle].buffer) - len;
    if (n > space) n = space;
    if (n > 0) {
        memcpy(g_sys_line_readers[handle].buffer + len, chunk, (size_t)n);
        len += (int)n;
        g_sys_line_readers[handle].len = len;
    }
    for (int i = 0; i < len; ++i) {
        if (g_sys_line_readers[handle].buffer[i] == '\n') {
            eshkol_sysbuiltin_value_t line = sys_make_string_len(g_sys_line_readers[handle].buffer, (size_t)i);
            int remaining = len - i - 1;
            if (remaining > 0)
                memmove(g_sys_line_readers[handle].buffer,
                        g_sys_line_readers[handle].buffer + i + 1,
                        (size_t)remaining);
            g_sys_line_readers[handle].len = remaining;
            return line;
        }
    }
    return sys_make_bool(0);
#else
    (void)handle_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_line_reader_close_v(eshkol_sysbuiltin_value_t handle_val) {
    int handle = (int)sys_extract_int64(handle_val);
    if (handle > 0 && handle < (int)(sizeof(g_sys_line_readers) / sizeof(g_sys_line_readers[0])) &&
        g_sys_line_readers[handle].active) {
        memset(&g_sys_line_readers[handle], 0, sizeof(g_sys_line_readers[handle]));
        return sys_make_bool(1);
    }
    return sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_fd_close_v(eshkol_sysbuiltin_value_t fd_val) {
#if defined(ESHKOL_VM_WASM)
    (void)fd_val;
    return sys_make_bool(0);
#elif defined(_WIN32)
    int fd = (int)sys_extract_int64(fd_val);
    return (fd >= 0 && _close(fd) == 0) ? sys_make_bool(1) : sys_make_bool(0);
#else
    int fd = (int)sys_extract_int64(fd_val);
    return (fd >= 0 && close(fd) == 0) ? sys_make_bool(1) : sys_make_bool(0);
#endif
}

/* ═══════════════════════════════════════════════════════════════════
 * ESH-0011 — portable event loop (kqueue / epoll / IOCP)
 *
 * Kernel work lives in lib/core/event_loop.c and its one selected backend;
 * everything here is tagged-value marshalling. The loop object is malloc'd and
 * the Scheme value is a plain integer handle, so nothing arena-resident ever
 * owns a kernel descriptor — see the memory-model note in
 * inc/eshkol/core/event_loop.h.
 *
 * Error contract, uniform across JIT / AOT / VM:
 *
 *   • `make-event-loop` returns #f when the platform has no event loop (wasm,
 *     unrecognised target) or the kernel refused to create one. This is the
 *     same "#f where descriptors do not exist" degradation `make-pipe` and
 *     `fd-write` already use, so the whole descriptor family behaves alike.
 *     A non-integer or out-of-range size raises.
 *   • Every *use* of a handle that is not currently open — add, remove, poll —
 *     raises a catchable condition. Use-after-close fails closed; it never
 *     silently no-ops.
 *   • `event-loop-close` returns #f rather than raising when the handle is
 *     already closed or unknown, so a double-close is observable without being
 *     fatal. That is the contract ESH-0010 specifies for handle lifecycles,
 *     and it is the one asymmetry in this surface: close is
 *     idempotent-observable, use fails closed.
 * ═══════════════════════════════════════════════════════════════════ */

#include "eshkol/core/event_loop.h"

/* eshkol_runtime_fatal() is defined in lib/core/runtime_errors_hosted.cpp and
 * raises a catchable condition through eshkol_raise() before returning — it
 * never returns. Forward-declared here for the same reason eshkol_type_error
 * is above: runtime.h pulls in tagged-value typedefs spelled for C++/C23 that
 * this C11 TU does not use. The first parameter is eshkol_exception_type_t,
 * whose ESHKOL_EXCEPTION_ERROR member is 0; lib/core/linear_solve_hosted.cpp
 * forward-declares the same symbol the same way. */
extern void eshkol_runtime_fatal(int type, const char* fmt, ...);
#define SYS_EVENT_LOOP_EXC_ERROR 0

/** Resolve a Scheme handle, raising catchably if it is closed or was never a
 *  loop. Never returns NULL — callers can use the result directly. */
static eshkol_event_loop_t* sys_event_loop_require(eshkol_sysbuiltin_value_t handle_val,
                                                   const char* proc_name) {
    const int64_t handle = sys_extract_int64(handle_val);
    eshkol_event_loop_t* loop = eshkol_event_loop_from_handle(handle);
    if (!loop) {
        eshkol_runtime_fatal(SYS_EVENT_LOOP_EXC_ERROR,
                             "%s: not an open event loop", proc_name);
    }
    return loop;
}

/** Turn a negative ESHKOL_EVENT_LOOP_* code into a catchable condition whose
 *  message says which limit was hit, not just that something failed. */
static void sys_event_loop_raise_rc(const char* proc_name, int rc, int os_error) {
    const char* why;
    switch (rc) {
        case ESHKOL_EVENT_LOOP_EINVAL:
            why = "invalid file descriptor or interest mask"; break;
        case ESHKOL_EVENT_LOOP_ENOMEM:
            why = "out of memory"; break;
        case ESHKOL_EVENT_LOOP_ENOTSUP:
            why = "this platform cannot watch that kind of object "
                  "(Linux epoll refuses regular files; watch pipes, sockets "
                  "or terminals)"; break;
        case ESHKOL_EVENT_LOOP_EFULL:
            why = "event loop is at its max-events capacity"; break;
        default:
            why = "operating system reported an error"; break;
    }
    eshkol_runtime_fatal(SYS_EVENT_LOOP_EXC_ERROR, "%s: %s (os error %d)",
                         proc_name, why, os_error);
}

static eshkol_sysbuiltin_value_t
eshkol_builtin_make_event_loop_v(eshkol_sysbuiltin_value_t max_events_val) {
    const int64_t requested = sys_extract_int64(max_events_val);
    if (requested <= 0 || requested > ESHKOL_EVENT_LOOP_MAX_EVENTS) {
        eshkol_runtime_fatal(SYS_EVENT_LOOP_EXC_ERROR,
                             "make-event-loop: max-events must be in 1..%d, got %lld",
                             ESHKOL_EVENT_LOOP_MAX_EVENTS, (long long)requested);
    }
    const int64_t handle = eshkol_event_loop_open_handle((int)requested);
    /* #f, not a raise: "this platform has no event loop" is a capability
     * question a program is entitled to ask without installing a handler. */
    return handle > 0 ? sys_make_int64(handle) : sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t
eshkol_builtin_event_loop_add_fd_v(eshkol_sysbuiltin_value_t loop_val,
                                    eshkol_sysbuiltin_value_t fd_val,
                                    eshkol_sysbuiltin_value_t events_val) {
    eshkol_event_loop_t* loop = sys_event_loop_require(loop_val, "event-loop-add-fd!");
    const int64_t fd = sys_extract_int64(fd_val);
    const int64_t events = sys_extract_int64(events_val);

    if (fd < 0 || fd > 0x7FFFFFFF) {
        eshkol_runtime_fatal(SYS_EVENT_LOOP_EXC_ERROR,
                             "event-loop-add-fd!: %lld is not a file descriptor",
                             (long long)fd);
    }
    if ((events & ESHKOL_EVENT_ALL) == 0) {
        eshkol_runtime_fatal(SYS_EVENT_LOOP_EXC_ERROR,
                             "event-loop-add-fd!: interest mask must include "
                             "1 (read) and/or 2 (write), got %lld",
                             (long long)events);
    }

    /* user_data carries the descriptor by default so a caller that ignores the
     * cookie still gets something meaningful back from a poll. */
    const int rc = eshkol_event_loop_add(loop, (int)fd, (int)events, (uint64_t)fd);
    if (rc != ESHKOL_EVENT_LOOP_OK)
        sys_event_loop_raise_rc("event-loop-add-fd!", rc,
                                eshkol_event_loop_last_os_error(loop));
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t
eshkol_builtin_event_loop_remove_fd_v(eshkol_sysbuiltin_value_t loop_val,
                                       eshkol_sysbuiltin_value_t fd_val) {
    eshkol_event_loop_t* loop = sys_event_loop_require(loop_val, "event-loop-remove-fd!");
    const int64_t fd = sys_extract_int64(fd_val);
    if (fd < 0 || fd > 0x7FFFFFFF) return sys_make_bool(0);

    const int rc = eshkol_event_loop_remove(loop, (int)fd);
    /* ENOENT is an answer, not a failure: "it is not being watched" is exactly
     * the state the caller asked for. Anything else is a real error. */
    if (rc == ESHKOL_EVENT_LOOP_ENOENT) return sys_make_bool(0);
    if (rc != ESHKOL_EVENT_LOOP_OK)
        sys_event_loop_raise_rc("event-loop-remove-fd!", rc,
                                eshkol_event_loop_last_os_error(loop));
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t
eshkol_builtin_event_loop_poll_v(eshkol_sysbuiltin_value_t loop_val,
                                  eshkol_sysbuiltin_value_t timeout_val) {
    eshkol_event_loop_t* loop = sys_event_loop_require(loop_val, "event-loop-poll");
    const int64_t timeout_ms = sys_extract_int64(timeout_val);

    const eshkol_event_t* events = NULL;
    int n = 0;
    const int rc = eshkol_event_loop_poll(loop, (int)timeout_ms, &events, &n);
    if (rc != ESHKOL_EVENT_LOOP_OK)
        sys_event_loop_raise_rc("event-loop-poll", rc,
                                eshkol_event_loop_last_os_error(loop));

    /* Build ((fd . events) ...) back-to-front so the list comes out in the
     * order the kernel reported. A timeout is the empty list, not #f — an
     * ordinary result a `for-each` handles without a special case. */
    eshkol_sysbuiltin_value_t list = sys_make_null();
    for (int i = n - 1; i >= 0; --i) {
        eshkol_sysbuiltin_value_t entry =
            sys_make_pair(sys_make_int64((int64_t)events[i].fd),
                          sys_make_int64((int64_t)events[i].events));
        list = sys_make_pair(entry, list);
    }
    return list;
}

static eshkol_sysbuiltin_value_t
eshkol_builtin_event_loop_close_v(eshkol_sysbuiltin_value_t loop_val) {
    const int64_t handle = sys_extract_int64(loop_val);
    /* Deliberately does not go through sys_event_loop_require: a double-close
     * reports #f instead of raising. See the contract note above. */
    return eshkol_event_loop_close_handle(handle) == ESHKOL_EVENT_LOOP_OK
               ? sys_make_bool(1) : sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_event_loop_backend_v(void) {
    /* Lets a test state which implementation it actually exercised instead of
     * assuming one from the host it happens to run on. */
    return sys_make_string(eshkol_event_loop_backend_name());
}

typedef struct {
    int active;
    int64_t tick;
    eshkol_sysbuiltin_value_t key;
    eshkol_sysbuiltin_value_t value;
} SysLruEntry;

typedef struct {
    int active;
    int max_size;
    int size;
    int64_t tick;
    SysLruEntry entries[32];
} SysLruCache;

static SysLruCache g_sys_lru_caches[16];

static int sys_values_equal_simple(eshkol_sysbuiltin_value_t a, eshkol_sysbuiltin_value_t b) {
    const char* as = sys_extract_string(a);
    const char* bs = sys_extract_string(b);
    if (as || bs) return as && bs && strcmp(as, bs) == 0;
    return a.type == b.type && a.flags == b.flags && a.data == b.data;
}

static int sys_lru_valid(int handle) {
    return handle > 0 && handle < (int)(sizeof(g_sys_lru_caches) / sizeof(g_sys_lru_caches[0])) &&
           g_sys_lru_caches[handle].active;
}

static int sys_lru_find(int handle, eshkol_sysbuiltin_value_t key) {
    if (!sys_lru_valid(handle)) return -1;
    for (int i = 0; i < g_sys_lru_caches[handle].max_size; ++i) {
        if (g_sys_lru_caches[handle].entries[i].active &&
            sys_values_equal_simple(g_sys_lru_caches[handle].entries[i].key, key))
            return i;
    }
    return -1;
}

static int sys_lru_alloc_entry(int handle) {
    if (!sys_lru_valid(handle)) return -1;
    for (int i = 0; i < g_sys_lru_caches[handle].max_size; ++i)
        if (!g_sys_lru_caches[handle].entries[i].active)
            return i;
    int evict = 0;
    int64_t oldest = g_sys_lru_caches[handle].entries[0].tick;
    for (int i = 1; i < g_sys_lru_caches[handle].max_size; ++i) {
        if (g_sys_lru_caches[handle].entries[i].tick < oldest) {
            oldest = g_sys_lru_caches[handle].entries[i].tick;
            evict = i;
        }
    }
    return evict;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_make_lru_cache_v(eshkol_sysbuiltin_value_t max_val) {
    int max_size = (int)sys_extract_int64(max_val);
    if (max_size <= 0) return sys_make_bool(0);
    if (max_size > 32) max_size = 32;
    for (int i = 1; i < (int)(sizeof(g_sys_lru_caches) / sizeof(g_sys_lru_caches[0])); ++i) {
        if (g_sys_lru_caches[i].active) continue;
        memset(&g_sys_lru_caches[i], 0, sizeof(g_sys_lru_caches[i]));
        g_sys_lru_caches[i].active = 1;
        g_sys_lru_caches[i].max_size = max_size;
        g_sys_lru_caches[i].tick = 1;
        return sys_make_int64((int64_t)i);
    }
    return sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_get_v(eshkol_sysbuiltin_value_t cache_val,
                                                           eshkol_sysbuiltin_value_t key_val) {
    int handle = (int)sys_extract_int64(cache_val);
    int idx = sys_lru_find(handle, key_val);
    if (idx < 0) return sys_make_bool(0);
    g_sys_lru_caches[handle].entries[idx].tick = ++g_sys_lru_caches[handle].tick;
    return g_sys_lru_caches[handle].entries[idx].value;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_set_v(eshkol_sysbuiltin_value_t cache_val,
                                                           eshkol_sysbuiltin_value_t key_val,
                                                           eshkol_sysbuiltin_value_t value_val) {
    int handle = (int)sys_extract_int64(cache_val);
    if (!sys_lru_valid(handle)) return sys_make_bool(0);
    int idx = sys_lru_find(handle, key_val);
    if (idx < 0) idx = sys_lru_alloc_entry(handle);
    if (idx < 0) return sys_make_bool(0);
    if (!g_sys_lru_caches[handle].entries[idx].active)
        g_sys_lru_caches[handle].size++;
    g_sys_lru_caches[handle].entries[idx].active = 1;
    g_sys_lru_caches[handle].entries[idx].tick = ++g_sys_lru_caches[handle].tick;
    g_sys_lru_caches[handle].entries[idx].key = key_val;
    g_sys_lru_caches[handle].entries[idx].value = value_val;
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_has_v(eshkol_sysbuiltin_value_t cache_val,
                                                           eshkol_sysbuiltin_value_t key_val) {
    return sys_make_bool(sys_lru_find((int)sys_extract_int64(cache_val), key_val) >= 0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_delete_v(eshkol_sysbuiltin_value_t cache_val,
                                                              eshkol_sysbuiltin_value_t key_val) {
    int handle = (int)sys_extract_int64(cache_val);
    int idx = sys_lru_find(handle, key_val);
    if (idx < 0) return sys_make_bool(0);
    memset(&g_sys_lru_caches[handle].entries[idx], 0, sizeof(g_sys_lru_caches[handle].entries[idx]));
    if (g_sys_lru_caches[handle].size > 0) g_sys_lru_caches[handle].size--;
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_clear_v(eshkol_sysbuiltin_value_t cache_val) {
    int handle = (int)sys_extract_int64(cache_val);
    if (!sys_lru_valid(handle)) return sys_make_bool(0);
    memset(g_sys_lru_caches[handle].entries, 0, sizeof(g_sys_lru_caches[handle].entries));
    g_sys_lru_caches[handle].size = 0;
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_lru_size_v(eshkol_sysbuiltin_value_t cache_val) {
    int handle = (int)sys_extract_int64(cache_val);
    return sys_lru_valid(handle) ? sys_make_int64((int64_t)g_sys_lru_caches[handle].size)
                                 : sys_make_int64(0);
}

static int sys_format_append(char* out, size_t cap, size_t* pos, const char* s, size_t len) {
    if (!out || !pos || !s) return 0;
    if (*pos + len >= cap) return 0;
    memcpy(out + *pos, s, len);
    *pos += len;
    out[*pos] = '\0';
    return 1;
}

static int sys_format_append_cstr(char* out, size_t cap, size_t* pos, const char* s) {
    return sys_format_append(out, cap, pos, s ? s : "", s ? strlen(s) : 0);
}

static double sys_extract_double_display(eshkol_sysbuiltin_value_t v) {
    if (v.type == SYS_TYPE_DOUBLE) {
        double d = 0.0;
        memcpy(&d, &v.data, sizeof(double));
        return d;
    }
    return (double)sys_extract_int64(v);
}

static int sys_format_append_value(char* out,
                                   size_t cap,
                                   size_t* pos,
                                   eshkol_sysbuiltin_value_t value,
                                   char directive) {
    char buf[128];
    switch (directive) {
    case 'd':
        snprintf(buf, sizeof(buf), "%lld", (long long)sys_extract_int64(value));
        return sys_format_append_cstr(out, cap, pos, buf);
    case 'x':
        snprintf(buf, sizeof(buf), "%llx", (unsigned long long)sys_extract_int64(value));
        return sys_format_append_cstr(out, cap, pos, buf);
    case 'f':
        eshkol_dtoa_shortest(buf, sizeof(buf), sys_extract_double_display(value));
        return sys_format_append_cstr(out, cap, pos, buf);
    case 's': {
        const char* s = sys_extract_string(value);
        if (s) {
            return sys_format_append_cstr(out, cap, pos, "\"") &&
                   sys_format_append_cstr(out, cap, pos, s) &&
                   sys_format_append_cstr(out, cap, pos, "\"");
        }
        /* fall through for non-strings */
    }
    case 'a':
    default: {
        const char* s = sys_extract_string(value);
        if (s) return sys_format_append_cstr(out, cap, pos, s);
        if (value.type == SYS_TYPE_INT64) {
            snprintf(buf, sizeof(buf), "%lld", (long long)sys_extract_int64(value));
            return sys_format_append_cstr(out, cap, pos, buf);
        }
        if (value.type == SYS_TYPE_DOUBLE) {
            eshkol_dtoa_shortest(buf, sizeof(buf), sys_extract_double_display(value));
            return sys_format_append_cstr(out, cap, pos, buf);
        }
        if (value.type == SYS_TYPE_BOOL)
            return sys_format_append_cstr(out, cap, pos, value.data ? "#t" : "#f");
        if (value.type == SYS_TYPE_NULL)
            return sys_format_append_cstr(out, cap, pos, "()");
        snprintf(buf, sizeof(buf), "#<value:%u>", (unsigned)value.type);
        return sys_format_append_cstr(out, cap, pos, buf);
    }
    }
}

static int sys_format_next_arg(eshkol_sysbuiltin_value_t* args,
                               eshkol_sysbuiltin_value_t* out) {
    if (!args || !out || args->type != SYS_TYPE_HEAP_PTR || args->flags != 0x00 ||
        args->data == 0)
        return 0;
    memcpy(out, (void*)(uintptr_t)args->data, sizeof(*out));
    memcpy(args, (char*)(uintptr_t)args->data + sizeof(*out), sizeof(*args));
    return 1;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_format_list_v(
    eshkol_sysbuiltin_value_t fmt_val,
    eshkol_sysbuiltin_value_t args_val) {
    const char* fmt = sys_extract_string(fmt_val);
    if (!fmt) return sys_make_bool(0);
    size_t fmt_len = strlen(fmt);
    char out[16384];
    size_t pos = 0;
    out[0] = '\0';

    for (size_t i = 0; i < fmt_len; i++) {
        char ch = fmt[i];
        if (ch != '~') {
            if (!sys_format_append(out, sizeof(out), &pos, &ch, 1)) return sys_make_bool(0);
            continue;
        }
        if (++i >= fmt_len) {
            if (!sys_format_append_cstr(out, sizeof(out), &pos, "~")) return sys_make_bool(0);
            break;
        }
        char directive = fmt[i];
        if (directive == '~') {
            if (!sys_format_append_cstr(out, sizeof(out), &pos, "~")) return sys_make_bool(0);
        } else if (directive == '%') {
            if (!sys_format_append_cstr(out, sizeof(out), &pos, "\n")) return sys_make_bool(0);
        } else if (directive == 'a' || directive == 's' || directive == 'd' ||
                   directive == 'x' || directive == 'f') {
            eshkol_sysbuiltin_value_t arg;
            if (!sys_format_next_arg(&args_val, &arg)) return sys_make_bool(0);
            if (!sys_format_append_value(out, sizeof(out), &pos, arg, directive))
                return sys_make_bool(0);
        } else {
            if (!sys_format_append_cstr(out, sizeof(out), &pos, "~") ||
                !sys_format_append(out, sizeof(out), &pos, &directive, 1))
                return sys_make_bool(0);
        }
    }

    return sys_make_string_len(out, pos);
}

typedef struct {
    int active;
    int listen_fd;
    int client_fd;
    int port;
} SysHttpServer;

static SysHttpServer g_sys_http_servers[8];

static int sys_http_server_valid(int handle) {
    return handle > 0 &&
           handle < (int)(sizeof(g_sys_http_servers) / sizeof(g_sys_http_servers[0])) &&
           g_sys_http_servers[handle].active;
}

static int sys_http_server_store(int listen_fd, int port) {
    for (int i = 1; i < (int)(sizeof(g_sys_http_servers) / sizeof(g_sys_http_servers[0])); i++) {
        if (!g_sys_http_servers[i].active) {
            g_sys_http_servers[i].active = 1;
            g_sys_http_servers[i].listen_fd = listen_fd;
            g_sys_http_servers[i].client_fd = -1;
            g_sys_http_servers[i].port = port;
            return i;
        }
    }
    return -1;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_server_create_v(eshkol_sysbuiltin_value_t port_val) {
    eshkol_capability_enforce("network", "http-server-create");
#if !defined(_WIN32)
    int requested_port = (int)sys_extract_int64(port_val);
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd >= 0) {
        int opt = 1;
        (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &opt, (socklen_t)sizeof(opt));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = htons((uint16_t)requested_port);
        if (bind(fd, (struct sockaddr*)&addr, sizeof(addr)) == 0 &&
            listen(fd, 8) == 0) {
            socklen_t addr_len = (socklen_t)sizeof(addr);
            if (getsockname(fd, (struct sockaddr*)&addr, &addr_len) == 0) {
                int handle = sys_http_server_store(fd, (int)ntohs(addr.sin_port));
                if (handle > 0) return sys_make_int64((int64_t)handle);
            }
        }
        close(fd);
    }
#else
    (void)port_val;
#endif
    return sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_server_port_v(eshkol_sysbuiltin_value_t server_val) {
    int handle = (int)sys_extract_int64(server_val);
    return sys_http_server_valid(handle) ? sys_make_int64((int64_t)g_sys_http_servers[handle].port)
                                         : sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_server_accept_v(
    eshkol_sysbuiltin_value_t server_val,
    eshkol_sysbuiltin_value_t buffer_val,
    eshkol_sysbuiltin_value_t timeout_val) {
#if !defined(_WIN32)
    int handle = (int)sys_extract_int64(server_val);
    int buffer_size = (int)sys_extract_int64(buffer_val);
    int timeout_ms = (int)sys_extract_int64(timeout_val);
    if (buffer_size < 128) buffer_size = 128;
    if (buffer_size > 65536) buffer_size = 65536;
    if (timeout_ms < 0) timeout_ms = 0;
    if (!sys_http_server_valid(handle)) return sys_make_bool(0);

    struct pollfd pfd;
    pfd.fd = g_sys_http_servers[handle].listen_fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, timeout_ms) <= 0 || !(pfd.revents & POLLIN))
        return sys_make_bool(0);

    int client_fd = accept(g_sys_http_servers[handle].listen_fd, NULL, NULL);
    if (client_fd < 0) return sys_make_bool(0);
    if (g_sys_http_servers[handle].client_fd >= 0)
        close(g_sys_http_servers[handle].client_fd);
    g_sys_http_servers[handle].client_fd = client_fd;

    char* buf = (char*)malloc((size_t)buffer_size + 1);
    if (!buf) return sys_make_bool(0);
    int total = 0;
    while (total < buffer_size) {
        ssize_t n = recv(client_fd, buf + total, (size_t)(buffer_size - total), 0);
        if (n <= 0) break;
        total += (int)n;
        buf[total] = '\0';
        if (strstr(buf, "\r\n\r\n") || strstr(buf, "\n\n")) break;
    }
    eshkol_sysbuiltin_value_t result = total > 0 ? sys_make_string_len(buf, (size_t)total)
                                                  : sys_make_bool(0);
    free(buf);
    return result;
#else
    (void)server_val; (void)buffer_val; (void)timeout_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_server_respond_v(
    eshkol_sysbuiltin_value_t server_val,
    eshkol_sysbuiltin_value_t status_val,
    eshkol_sysbuiltin_value_t type_val,
    eshkol_sysbuiltin_value_t body_val) {
#if !defined(_WIN32)
    int handle = (int)sys_extract_int64(server_val);
    int status = (int)sys_extract_int64(status_val);
    const char* content_type = sys_extract_string(type_val);
    const char* body = sys_extract_string(body_val);
    if (!sys_http_server_valid(handle) || g_sys_http_servers[handle].client_fd < 0 || !body)
        return sys_make_bool(0);
    if (status <= 0) status = 200;
    const char* reason = status == 404 ? "Not Found" :
                         status == 500 ? "Internal Server Error" :
                         status == 400 ? "Bad Request" : "OK";
    const char* ctype = (content_type && *content_type) ? content_type : "text/plain";
    size_t body_len = strlen(body);
    char header[512];
    int hlen = snprintf(header, sizeof(header),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: %s\r\n"
                        "Content-Length: %lld\r\n"
                        "Connection: close\r\n\r\n",
                        status, reason, ctype, (long long)body_len);
    int ok = hlen > 0 && hlen < (int)sizeof(header) &&
             send(g_sys_http_servers[handle].client_fd, header, (size_t)hlen, 0) == hlen &&
             send(g_sys_http_servers[handle].client_fd, body, body_len, 0) == (ssize_t)body_len;
    close(g_sys_http_servers[handle].client_fd);
    g_sys_http_servers[handle].client_fd = -1;
    return sys_make_bool(ok);
#else
    (void)server_val; (void)status_val; (void)type_val; (void)body_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_server_close_v(eshkol_sysbuiltin_value_t server_val) {
    int handle = (int)sys_extract_int64(server_val);
    if (!sys_http_server_valid(handle)) return sys_make_bool(0);
#if !defined(_WIN32)
    if (g_sys_http_servers[handle].client_fd >= 0) close(g_sys_http_servers[handle].client_fd);
    if (g_sys_http_servers[handle].listen_fd >= 0) close(g_sys_http_servers[handle].listen_fd);
#endif
    memset(&g_sys_http_servers[handle], 0, sizeof(g_sys_http_servers[handle]));
    return sys_make_bool(1);
}

static int sys_http_request_parse_url(const char* url, char* host, size_t host_cap,
                                      int* port, char* path, size_t path_cap) {
    if (!url || !host || !port || !path || host_cap == 0 || path_cap == 0)
        return 0;
    const char* prefix = "http://";
    size_t prefix_len = strlen(prefix);
    if (strncmp(url, prefix, prefix_len) != 0) return 0;
    const char* host_start = url + prefix_len;
    const char* path_start = host_start;
    while (*path_start && *path_start != '/') path_start++;
    const char* colon = NULL;
    for (const char* p = host_start; p < path_start; p++) {
        if (*p == ':') colon = p;
    }
    size_t host_len = (size_t)((colon ? colon : path_start) - host_start);
    if (host_len == 0 || host_len >= host_cap) return 0;
    memcpy(host, host_start, host_len);
    host[host_len] = '\0';
    *port = 80;
    if (colon) {
        int parsed_port = atoi(colon + 1);
        if (parsed_port <= 0 || parsed_port > 65535) return 0;
        *port = parsed_port;
    }
    if (*path_start) {
        size_t path_len = strlen(path_start);
        if (path_len >= path_cap) return 0;
        memcpy(path, path_start, path_len + 1);
    } else {
        snprintf(path, path_cap, "/");
    }
    return 1;
}

static int sys_http_request_connect(const char* host, int port, int timeout_ms) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    char port_buf[16];
    snprintf(port_buf, sizeof(port_buf), "%d", port);
    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = NULL;
    if (getaddrinfo(host, port_buf, &hints, &res) != 0) return -1;
    int fd = -1;
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        struct timeval tv;
        tv.tv_sec = timeout_ms > 0 ? timeout_ms / 1000 : 30;
        tv.tv_usec = timeout_ms > 0 ? (timeout_ms % 1000) * 1000 : 0;
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, (socklen_t)sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, (socklen_t)sizeof(tv));
        if (connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
#else
    (void)host; (void)port; (void)timeout_ms;
    return -1;
#endif
}

static eshkol_sysbuiltin_value_t sys_http_response_value(int status,
                                                         const char* headers,
                                                         size_t headers_len,
                                                         const char* body,
                                                         size_t body_len) {
    eshkol_sysbuiltin_value_t body_value = sys_make_string_len(body ? body : "", body_len);
    eshkol_sysbuiltin_value_t headers_value = sys_make_string_len(headers ? headers : "", headers_len);
    if (body_value.type != SYS_TYPE_HEAP_PTR || headers_value.type != SYS_TYPE_HEAP_PTR)
        return sys_make_bool(0);
    return sys_make_pair(sys_make_int64((int64_t)status),
                         sys_make_pair(headers_value,
                                       sys_make_pair(body_value, sys_make_null())));
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_request_v(
    eshkol_sysbuiltin_value_t method_val,
    eshkol_sysbuiltin_value_t url_val,
    eshkol_sysbuiltin_value_t headers_val,
    eshkol_sysbuiltin_value_t body_val,
    eshkol_sysbuiltin_value_t timeout_val) {
    eshkol_capability_enforce("network", "http-request");
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    const char* method = sys_extract_string(method_val);
    const char* url = sys_extract_string(url_val);
    const char* headers = sys_extract_string(headers_val);
    const char* body = sys_extract_string(body_val);
    char host[256];
    char path[2048];
    int port = 80;
    int timeout_ms = (int)sys_extract_int64(timeout_val);
    if (timeout_ms <= 0) timeout_ms = 30000;
    /* The request line and the header block are decided before a socket
     * exists. A method that is not a token, a target that is not one of the
     * four request-target forms, or a header line carrying a control byte or
     * a line break is an error the program catches, naming the field. */
    const char* offending =
        eshkol_http_request_offending_field(method, NULL, headers);
    if (offending) sys_protocol_refusal("http-request", offending);
    if (!method || !*method ||
        !sys_http_request_parse_url(url, host, sizeof(host), &port, path, sizeof(path)))
        return sys_make_bool(0);
    if (!eshkol_http_valid_request_target(path))
        sys_protocol_refusal("http-request", "request-target");
    if (!eshkol_http_valid_authority(host))
        sys_protocol_refusal("http-request", "Host header");

    /* Re-render the caller's header block from the validated parse, with
     * canonical CRLF endings, so the bytes written to the socket are the
     * lines the grammar admitted rather than the caller's own bytes. */
    char rendered_headers[4096];
    size_t rendered_len = 0;
    if (!eshkol_http_render_header_block(headers, rendered_headers,
                                         sizeof(rendered_headers), &rendered_len))
        sys_protocol_refusal("http-request", "header");

    int fd = sys_http_request_connect(host, port, timeout_ms);
    if (fd < 0) return sys_make_bool(0);

    const char* body_data = body ? body : "";
    size_t body_len = body ? strlen(body) : 0;
    char header[8192];
    int hlen = snprintf(header, sizeof(header),
                        "%s %s HTTP/1.1\r\n"
                        "Host: %s\r\n"
                        "Connection: close\r\n"
                        "%s"
                        "Content-Length: %lld\r\n\r\n",
                        method, path, host,
                        rendered_headers,
                        (long long)body_len);
    int ok = hlen > 0 && hlen < (int)sizeof(header);
    if (ok) ok = send(fd, header, (size_t)hlen, 0) == hlen;
    if (ok && body_len > 0)
        ok = send(fd, body_data, body_len, 0) == (ssize_t)body_len;

    if (ok) {
        size_t cap = 65536;
        size_t total = 0;
        int oversized = 0;
        char* response = (char*)malloc(cap + 1);
        if (response) {
            for (;;) {
                if (total == cap) {
                    if (cap >= ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES) {
                        char probe = 0;
                        ssize_t extra = recv(fd, &probe, 1, 0);
                        if (extra > 0) oversized = 1;
                        break;
                    }
                    size_t next_cap = cap * 2;
                    if (next_cap > ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES)
                        next_cap = ESHKOL_HTTP_RAW_MAX_RESPONSE_BYTES;
                    char* grown = (char*)realloc(response, next_cap + 1);
                    if (!grown) {
                        free(response);
                        response = NULL;
                        break;
                    }
                    response = grown;
                    cap = next_cap;
                }
                ssize_t n = recv(fd, response + total, cap - total, 0);
                if (n <= 0) break;
                total += (size_t)n;
            }
            close(fd);
            if (!response) return sys_make_bool(0);
            if (oversized) {
                free(response);
                sys_protocol_refusal("http-request", "oversized HTTP response");
            }
            response[total] = '\0';
            eshkol_http_parsed_response_t parsed;
            const char* resp_offending = NULL;
            if (!eshkol_http_parse_response(response, total, &parsed, &resp_offending)) {
                free(response);
                sys_protocol_refusal("http-request",
                                     resp_offending ? resp_offending : "response");
            }
            const char* body_ptr = response + parsed.body_offset;
            size_t body_len = parsed.body_length;
            char* decoded = NULL;
            if (parsed.is_chunked) {
                decoded = (char*)malloc(parsed.body_length + 1);
                if (!decoded) {
                    free(response);
                    return sys_make_bool(0);
                }
                size_t decoded_len = 0;
                if (!eshkol_http_decode_chunked(body_ptr, parsed.body_length,
                                                decoded, parsed.body_length,
                                                &decoded_len)) {
                    free(decoded);
                    free(response);
                    sys_protocol_refusal("http-request", "chunked response body");
                }
                decoded[decoded_len] = '\0';
                body_ptr = decoded;
                body_len = decoded_len;
            }
            eshkol_sysbuiltin_value_t result =
                sys_http_response_value(parsed.status, response, parsed.header_length,
                                        body_ptr, body_len);
            free(decoded);
            free(response);
            return result;
        }
    }
    close(fd);
#else
    (void)method_val; (void)url_val; (void)headers_val; (void)body_val; (void)timeout_val;
#endif
    return sys_make_bool(0);
}

typedef struct {
    int active;
    int fd;
    int closed;
    /* An open fragment sequence: the data opcode the sequence began with and
     * the bytes gathered so far. RFC 6455 section 5.4 delivers a message only
     * once FIN arrives, so a fragment is never surfaced as a whole frame. */
    int fragment_opcode;
    char* fragment_data;
    size_t fragment_length;
} SysWebSocketClient;

static SysWebSocketClient g_sys_websocket_clients[16];

static int sys_ws_parse_url(const char* url, char* host, size_t host_cap,
                            int* port, char* path, size_t path_cap) {
    if (!url) return 0;
    const char* prefix = "ws://";
    size_t prefix_len = strlen(prefix);
    if (strncmp(url, prefix, prefix_len) != 0) return 0;
    char http_url[4096];
    int n = snprintf(http_url, sizeof(http_url), "http://%s", url + prefix_len);
    if (n <= 0 || n >= (int)sizeof(http_url)) return 0;
    return sys_http_request_parse_url(http_url, host, host_cap, port, path, path_cap);
}

static int sys_ws_valid(int handle) {
    return handle > 0 &&
           handle < (int)(sizeof(g_sys_websocket_clients) / sizeof(g_sys_websocket_clients[0])) &&
           g_sys_websocket_clients[handle].active &&
           !g_sys_websocket_clients[handle].closed;
}

static int sys_ws_store(int fd) {
    for (int i = 1; i < (int)(sizeof(g_sys_websocket_clients) / sizeof(g_sys_websocket_clients[0])); i++) {
        if (!g_sys_websocket_clients[i].active) {
            g_sys_websocket_clients[i].active = 1;
            g_sys_websocket_clients[i].fd = fd;
            g_sys_websocket_clients[i].closed = 0;
            return i;
        }
    }
    return -1;
}

static int sys_ws_send_all(int fd, const void* data, size_t len) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    const char* p = (const char*)data;
    size_t sent_total = 0;
    while (sent_total < len) {
        ssize_t n = send(fd, p + sent_total, len - sent_total, 0);
        if (n <= 0) return 0;
        sent_total += (size_t)n;
    }
    return 1;
#else
    (void)fd; (void)data; (void)len;
    return 0;
#endif
}

/* RFC 6455 section 5.3: a client frame carries a masking key drawn fresh for
 * that frame and a payload masked with it. The key comes from the operating
 * system's cryptographic source; when that source cannot be read the frame is
 * not sent, because an all-zero or guessable key is the thing masking exists
 * to prevent. */
static int sys_ws_send_frame(int fd, int opcode, const void* data, size_t len) {
    unsigned char header[14];
    int hlen;
    unsigned char mask[4];
    if (!eshkol_ws_generate_mask(mask)) return 0;
    hlen = eshkol_ws_write_frame_header(header, opcode, len, mask);
    if (!sys_ws_send_all(fd, header, (size_t)hlen)) return 0;
    if (len == 0) return 1;

    const unsigned char* payload = (const unsigned char*)data;
    unsigned char chunk[4096];
    size_t offset = 0;
    while (offset < len) {
        size_t span = len - offset;
        if (span > sizeof(chunk)) span = sizeof(chunk);
        memcpy(chunk, payload + offset, span);
        /* The key index follows the payload offset, not the chunk's, so a
         * payload larger than one chunk is masked correctly. */
        eshkol_ws_mask_payload(chunk, span, offset, mask);
        if (!sys_ws_send_all(fd, chunk, span)) return 0;
        offset += span;
    }
    return 1;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_websocket_connect_v(
    eshkol_sysbuiltin_value_t url_val,
    eshkol_sysbuiltin_value_t headers_val) {
    eshkol_capability_enforce("network", "websocket-connect");
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    const char* url = sys_extract_string(url_val);
    const char* headers = sys_extract_string(headers_val);
    char host[256];
    char path[2048];
    int port = 80;
    /* Caller-supplied headers and the URL-derived target and authority are
     * decided against the grammar before a socket exists. */
    const char* offending =
        eshkol_http_request_offending_field_ex("GET", NULL, headers, 1);
    if (offending) sys_protocol_refusal("websocket-connect", offending);
    if (!sys_ws_parse_url(url, host, sizeof(host), &port, path, sizeof(path)))
        return sys_make_bool(0);
    if (!eshkol_http_valid_request_target(path))
        sys_protocol_refusal("websocket-connect", "request-target");
    if (!eshkol_http_valid_authority(host))
        sys_protocol_refusal("websocket-connect", "Host header");

    char rendered_headers[2048];
    if (!eshkol_http_render_header_block(headers, rendered_headers,
                                         sizeof(rendered_headers), NULL))
        sys_protocol_refusal("websocket-connect", "header");

    /* One key per handshake, from the operating system's cryptographic
     * source. Without it there is nothing to check the server's answer
     * against, so the connection is not attempted. */
    char ws_key[ESHKOL_WS_KEY_CAPACITY];
    if (!eshkol_ws_generate_key(ws_key, sizeof(ws_key)))
        sys_protocol_refusal("websocket-connect", "Sec-WebSocket-Key source");

    int fd = sys_http_request_connect(host, port, 5000);
    if (fd < 0) return sys_make_bool(0);

    char request[4096];
    int n = snprintf(request, sizeof(request),
                     "GET %s HTTP/1.1\r\n"
                     "Host: %s\r\n"
                     "Upgrade: websocket\r\n"
                     "Connection: Upgrade\r\n"
                     "Sec-WebSocket-Version: 13\r\n"
                     "Sec-WebSocket-Key: %s\r\n"
                     "%s"
                     "\r\n",
                     path, host, ws_key, rendered_headers);
    if (n > 0 && n < (int)sizeof(request) && sys_ws_send_all(fd, request, (size_t)n)) {
        char response[4096];
        ssize_t r = recv(fd, response, sizeof(response) - 1, 0);
        if (r > 0) {
            response[r] = '\0';
            /* RFC 6455 section 4.1: the handshake completes only on 101 with
             * Upgrade and Connection naming the upgrade, and with
             * Sec-WebSocket-Accept equal to the value derived from the key
             * this connection sent. Anything else leaves the socket closed. */
            if (eshkol_ws_handshake_refusal(response, (size_t)r, ws_key) == NULL) {
                int handle = sys_ws_store(fd);
                if (handle > 0) return sys_make_int64((int64_t)handle);
            }
        }
    }
    close(fd);
#else
    (void)url_val; (void)headers_val;
#endif
    return sys_make_bool(0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_websocket_send_v(
    eshkol_sysbuiltin_value_t ws_val,
    eshkol_sysbuiltin_value_t data_val) {
    int handle = (int)sys_extract_int64(ws_val);
    const char* data = sys_extract_string(data_val);
    if (!sys_ws_valid(handle) || !data) return sys_make_bool(0);
    return sys_make_bool(sys_ws_send_frame(g_sys_websocket_clients[handle].fd, 1,
                                           data, strlen(data)));
}

static eshkol_sysbuiltin_value_t eshkol_builtin_websocket_send_binary_v(
    eshkol_sysbuiltin_value_t ws_val,
    eshkol_sysbuiltin_value_t data_val) {
    int handle = (int)sys_extract_int64(ws_val);
    const char* data = sys_extract_string(data_val);
    if (!sys_ws_valid(handle) || !data) return sys_make_bool(0);
    return sys_make_bool(sys_ws_send_frame(g_sys_websocket_clients[handle].fd, 2,
                                           data, strlen(data)));
}

#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
/**
 * @brief Fails the connection: reports the close code, then closes.
 *
 * RFC 6455 section 7.1.7 fails a connection by sending a Close frame with the
 * code and closing the socket. Returning while the stream sits mid-frame is
 * what must not happen: a later read would parse attacker-chosen payload
 * bytes as a frame header, putting the frame type and length under the peer's
 * control. Any gathered fragment is released with the connection.
 *
 * @param handle     WebSocket handle, already validated.
 * @param close_code Close code to report, or 0 to close without one.
 * @return False, the value every refusal on this path returns.
 */
static eshkol_sysbuiltin_value_t sys_ws_fail_connection(int handle,
                                                        int close_code) {
    SysWebSocketClient* client = &g_sys_websocket_clients[handle];
    if (close_code > 0) {
        unsigned char body[2];
        body[0] = (unsigned char)((close_code >> 8) & 0xff);
        body[1] = (unsigned char)(close_code & 0xff);
        (void)sys_ws_send_frame(client->fd, 8, (const char*)body, 2);
    }
    if (client->fragment_data) {
        free(client->fragment_data);
        client->fragment_data = NULL;
    }
    client->fragment_length = 0;
    client->fragment_opcode = 0;
    close(client->fd);
    client->closed = 1;
    return sys_make_bool(0);
}
#endif

static eshkol_sysbuiltin_value_t eshkol_builtin_websocket_receive_v(
    eshkol_sysbuiltin_value_t ws_val,
    eshkol_sysbuiltin_value_t timeout_val) {
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    int handle = (int)sys_extract_int64(ws_val);
    int timeout_ms = (int)sys_extract_int64(timeout_val);
    if (timeout_ms < 0) timeout_ms = 0;
    if (!sys_ws_valid(handle)) return sys_make_bool(0);
    int fd = g_sys_websocket_clients[handle].fd;
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, timeout_ms) <= 0 || !(pfd.revents & POLLIN))
        return sys_make_bool(0);

    unsigned char hdr[2];
    if (recv(fd, hdr, 2, MSG_WAITALL) != 2)
        return sys_ws_fail_connection(handle, 0);
    int fin = (hdr[0] & 0x80) != 0;
    int opcode = hdr[0] & 0x0f;
    uint64_t len = hdr[1] & 0x7f;
    if (len == 126) {
        unsigned char ext[2];
        if (recv(fd, ext, 2, MSG_WAITALL) != 2)
            return sys_ws_fail_connection(handle, 0);
        len = ((uint64_t)ext[0] << 8) | ext[1];
    } else if (len == 127) {
        unsigned char ext[8];
        if (recv(fd, ext, 8, MSG_WAITALL) != 8)
            return sys_ws_fail_connection(handle, 0);
        len = 0;
        for (int i = 0; i < 8; i++) len = (len << 8) | ext[i];
    }

    /* Judged before a byte of payload is read, and any refusal fails the
     * connection rather than returning with the stream mid-frame. */
    {
        const int in_fragment =
            g_sys_websocket_clients[handle].fragment_opcode != 0;
        const eshkol_ws_frame_verdict verdict =
            eshkol_ws_examine_frame(hdr[0], hdr[1], len, in_fragment);
        if (verdict != ESHKOL_WS_FRAME_OK)
            return sys_ws_fail_connection(handle,
                                          eshkol_ws_frame_close_code(verdict));
    }

    char* payload = (char*)malloc((size_t)len + 1);
    if (!payload) return sys_ws_fail_connection(handle, 1011);
    if (len > 0 && recv(fd, payload, (size_t)len, MSG_WAITALL) != (ssize_t)len) {
        free(payload);
        return sys_ws_fail_connection(handle, 0);
    }
    payload[len] = '\0';

    /* A control frame is answered or reported immediately; it never joins a
     * fragment sequence (RFC 6455 section 5.5 allows one to arrive inside
     * one). A ping is answered with the pong the RFC requires. */
    if (opcode & 0x08) {
        const char* control_type = opcode == 9 ? "ping" :
                                   opcode == 10 ? "pong" :
                                   opcode == 8 ? "close" : "unknown";
        if (opcode == 9) (void)sys_ws_send_frame(fd, 10, payload, (size_t)len);
        if (opcode == 8) g_sys_websocket_clients[handle].closed = 1;
        eshkol_sysbuiltin_value_t control = sys_make_pair(
            sys_make_string(control_type),
            sys_make_string_len(payload, (size_t)len));
        free(payload);
        return control;
    }

    /* A data frame: gather it, and surface a message only on FIN. */
    {
        SysWebSocketClient* client = &g_sys_websocket_clients[handle];
        const int message_opcode =
            opcode == 0 ? client->fragment_opcode : opcode;
        size_t total = client->fragment_length + (size_t)len;
        char* gathered;
        if (total > eshkol_ws_max_frame_bytes()) {
            free(payload);
            return sys_ws_fail_connection(handle, 1009);
        }
        gathered = (char*)realloc(client->fragment_data, total + 1);
        if (!gathered) {
            free(payload);
            return sys_ws_fail_connection(handle, 1011);
        }
        if (len > 0) memcpy(gathered + client->fragment_length, payload, (size_t)len);
        gathered[total] = '\0';
        free(payload);
        client->fragment_data = gathered;
        client->fragment_length = total;
        if (!fin) {
            client->fragment_opcode = message_opcode;
            return sys_make_bool(0);
        }
        client->fragment_opcode = 0;
        client->fragment_data = NULL;
        client->fragment_length = 0;
        if (message_opcode == 1 && !eshkol_ws_valid_utf8(gathered, total)) {
            free(gathered);
            /* Section 8.1: a text message that is not UTF-8 fails the
             * connection, with the 1007 the RFC names for it. */
            return sys_ws_fail_connection(handle, 1007);
        }
        {
            eshkol_sysbuiltin_value_t result = sys_make_pair(
                sys_make_string(message_opcode == 1 ? "text" : "binary"),
                sys_make_string_len(gathered, total));
            free(gathered);
            return result;
        }
    }
#else
    (void)ws_val; (void)timeout_val;
    return sys_make_bool(0);
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_websocket_close_v(eshkol_sysbuiltin_value_t ws_val) {
    int handle = (int)sys_extract_int64(ws_val);
    if (!sys_ws_valid(handle)) return sys_make_bool(0);
#if !defined(_WIN32) && !defined(ESHKOL_VM_WASM)
    (void)sys_ws_send_frame(g_sys_websocket_clients[handle].fd, 8, "", 0);
    close(g_sys_websocket_clients[handle].fd);
    if (g_sys_websocket_clients[handle].fragment_data)
        free(g_sys_websocket_clients[handle].fragment_data);
#endif
    memset(&g_sys_websocket_clients[handle], 0, sizeof(g_sys_websocket_clients[handle]));
    return sys_make_bool(1);
}

static char g_sys_http_proxy_url[512];
static char g_sys_http_tls_cert[512];
static char g_sys_http_tls_key[512];
static char g_sys_http_tls_ca[512];

static eshkol_sysbuiltin_value_t eshkol_builtin_http_set_proxy_v(eshkol_sysbuiltin_value_t proxy_val) {
    const char* proxy = sys_extract_string(proxy_val);
    if (!proxy || strlen(proxy) >= sizeof(g_sys_http_proxy_url))
        return sys_make_bool(0);
    snprintf(g_sys_http_proxy_url, sizeof(g_sys_http_proxy_url), "%s", proxy);
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_http_set_tls_client_cert_v(
    eshkol_sysbuiltin_value_t cert_val,
    eshkol_sysbuiltin_value_t key_val,
    eshkol_sysbuiltin_value_t ca_val) {
    const char* cert = sys_extract_string(cert_val);
    const char* key = sys_extract_string(key_val);
    const char* ca = sys_extract_string(ca_val);
    if (!cert || !key || !ca ||
        strlen(cert) >= sizeof(g_sys_http_tls_cert) ||
        strlen(key) >= sizeof(g_sys_http_tls_key) ||
        strlen(ca) >= sizeof(g_sys_http_tls_ca))
        return sys_make_bool(0);
    snprintf(g_sys_http_tls_cert, sizeof(g_sys_http_tls_cert), "%s", cert);
    snprintf(g_sys_http_tls_key, sizeof(g_sys_http_tls_key), "%s", key);
    snprintf(g_sys_http_tls_ca, sizeof(g_sys_http_tls_ca), "%s", ca);
    return sys_make_bool(1);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_display_error_v(eshkol_sysbuiltin_value_t str_val) {
    const char* str = sys_extract_string(str_val);
    if (!str) return sys_make_bool(0);
    fputs(str, stderr);
    fflush(stderr);
    return sys_make_bool(1);
}

/* Tree-sitter's Scheme ABI lives in agent_system_builtins.c and delegates to
 * the bundled parser/grammar runtime.  Keeping it out of this core file is
 * deliberate: the former code here was a line-classification heuristic, not
 * Tree-sitter, and could silently return plausible but incorrect syntax. */

static int sys_utf8_encode_codepoint(int cp, char* out) {
    if (!out) return 0;
    if (cp < 0) cp = ' ';
    if (cp < 0x80) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6));
        out[1] = (char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12));
        out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F));
        return 3;
    }
    if (cp <= 0x10FFFF) {
        out[0] = (char)(0xF0 | (cp >> 18));
        out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        out[2] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[3] = (char)(0x80 | (cp & 0x3F));
        return 4;
    }
    out[0] = ' ';
    return 1;
}

static const char* sys_extract_string_or_char(eshkol_sysbuiltin_value_t v,
                                              char char_buf[5]) {
    const char* s = sys_extract_string(v);
    if (s) return s;
    if (v.type == SYS_TYPE_INT64 || v.type == SYS_TYPE_DOUBLE || v.type == SYS_TYPE_CHAR) {
        int n = sys_utf8_encode_codepoint((int)sys_extract_int64(v), char_buf);
        char_buf[n] = '\0';
        return char_buf;
    }
    return NULL;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_string_ends_with_v(
    eshkol_sysbuiltin_value_t str_val,
    eshkol_sysbuiltin_value_t suffix_val) {
    char suffix_buf[5];
    const char* s = sys_extract_string(str_val);
    const char* suffix = sys_extract_string_or_char(suffix_val, suffix_buf);
    if (!s || !suffix) return sys_make_bool(0);
    size_t s_len = strlen(s);
    size_t suffix_len = strlen(suffix);
    if (suffix_len > s_len) return sys_make_bool(0);
    return sys_make_bool(memcmp(s + s_len - suffix_len, suffix, suffix_len) == 0);
}

static eshkol_sysbuiltin_value_t eshkol_builtin_string_index_of_v(
    eshkol_sysbuiltin_value_t str_val,
    eshkol_sysbuiltin_value_t sub_val,
    eshkol_sysbuiltin_value_t start_val) {
    char sub_buf[5];
    const char* s = sys_extract_string(str_val);
    const char* sub = sys_extract_string_or_char(sub_val, sub_buf);
    if (!s || !sub) return sys_make_bool(0);
    int64_t start = (int64_t)start_val.data;
    size_t s_len = strlen(s);
    if (start < 0) start = 0;
    if ((size_t)start > s_len) return sys_make_bool(0);
    if (*sub == '\0') return sys_make_int64(start);
    const char* found = strstr(s + start, sub);
    if (!found) return sys_make_bool(0);
    return sys_make_int64((int64_t)(found - s));
}

static eshkol_sysbuiltin_value_t eshkol_builtin_string_pad_v(
    eshkol_sysbuiltin_value_t str_val,
    eshkol_sysbuiltin_value_t width_val,
    eshkol_sysbuiltin_value_t ch_val,
    int left) {
    const char* s = sys_extract_string(str_val);
    if (!s) return sys_make_bool(0);
    int64_t width = (int64_t)width_val.data;
    size_t s_len = strlen(s);
    if (width <= (int64_t)s_len) return sys_make_string(s);
    if (width > 1000000) width = 1000000;
    char enc[4];
    int enc_len = sys_utf8_encode_codepoint((int)((int64_t)ch_val.data), enc);
    int64_t pad_count = width - (int64_t)s_len;
    size_t out_len = s_len + (size_t)pad_count * (size_t)enc_len;
    char* out = (char*)malloc(out_len + 1);
    if (!out) return sys_make_bool(0);
    char* p = out;
    if (!left) {
        memcpy(p, s, s_len);
        p += s_len;
    }
    for (int64_t i = 0; i < pad_count; i++) {
        memcpy(p, enc, (size_t)enc_len);
        p += enc_len;
    }
    if (left) {
        memcpy(p, s, s_len);
        p += s_len;
    }
    *p = '\0';
    eshkol_sysbuiltin_value_t result = sys_make_string(out);
    free(out);
    return result;
}

/* ═══════════════════════════════════════════════════════════════════
 * KB Persistence — save/load knowledge bases
 * ═══════════════════════════════════════════════════════════════════ */

#define KB_FILE_MAGIC 0x45534B42 /* "ESKB" */

/* Delegate to C++ implementations in kb_persistence.cpp.
 * Public surface: (kb-save path kb) — path first, kb second (matches VM and bench code). */
extern void eshkol_kb_save_tagged(void* arena,
                                   const void* path_tv,
                                   const void* kb_tv,
                                   void* result);
extern void eshkol_kb_load_tagged(void* arena,
                                   const void* path_tv,
                                   void* result);

static eshkol_sysbuiltin_value_t eshkol_builtin_kb_save_v(eshkol_sysbuiltin_value_t path_val,
                                                           eshkol_sysbuiltin_value_t kb_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    if (!sys_require_capability("file-write")) return sys_make_bool(0);
    void* arena = get_global_arena();
    eshkol_kb_save_tagged(arena, &path_val, &kb_val, &result);
    return result;
}

static eshkol_sysbuiltin_value_t eshkol_builtin_kb_load_v(eshkol_sysbuiltin_value_t path_val) {
    eshkol_sysbuiltin_value_t result = {0, 0, 0, 0, 0};
    if (!sys_require_capability("file-read")) return sys_make_null();
    void* arena = get_global_arena();
    eshkol_kb_load_tagged(arena, &path_val, &result);
    return result;
}

/* ═══════════════════════════════════════════════════════════════════
 * Tensor Token Estimation
 * ═══════════════════════════════════════════════════════════════════ */

/* Estimate number of tokens a tensor would produce if serialized as text.
 * Useful for context window management in LLM agents. */
/* Forward reference — eshkol_tensor_t_ffi defined below in Tensor Persistence section */
struct eshkol_tensor_ffi_fwd;

static eshkol_sysbuiltin_value_t eshkol_builtin_tensor_token_estimate_v(eshkol_sysbuiltin_value_t tensor_val) {
    if (tensor_val.type != SYS_TYPE_HEAP_PTR) return sys_make_int64(0);
    /* Read total_elements (offset 24) and num_dimensions (offset 8) directly
     * from the tensor struct without requiring the typedef in scope. */
    void* t = (void*)(uintptr_t)tensor_val.data;
    if (!t) return sys_make_int64(0);
    uint64_t num_dims = *((uint64_t*)((char*)t + 8));   /* num_dimensions at offset 8 */
    uint64_t total = *((uint64_t*)((char*)t + 24));      /* total_elements at offset 24 */
    int64_t estimate = (int64_t)total * 8 + (int64_t)num_dims * 5 + 10;
    return sys_make_int64(estimate);
}

/* ═══════════════════════════════════════════════════════════════════
 * Memory-mapped file I/O
 * ═══════════════════════════════════════════════════════════════════ */

#ifndef _WIN32
#include <sys/mman.h>
#endif

/* file-mmap returns (addr . size) cons pair where addr is the raw mapped pointer.
 * The mapping stays alive until file-munmap is called. */
static eshkol_sysbuiltin_value_t eshkol_builtin_file_mmap_v(eshkol_sysbuiltin_value_t path_val) {
    const char* path = sys_extract_string(path_val);
    if (!path) return sys_make_null();
    if (!sys_require_capability("file-read")) return sys_make_null();
#ifndef _WIN32
    int fd = open(path, O_RDONLY);
    if (fd < 0) return sys_make_null();
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return sys_make_null(); }
    size_t len = (size_t)st.st_size;
    void* mapped = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return sys_make_null();

    /* Return the mapped pointer as a string-like heap value.
     * Caller must use file-munmap to release. We store the mapping
     * in an arena-allocated header so the runtime can display it,
     * but the actual data pointer is the mmap region. */
    void* arena = get_global_arena();
    if (!arena) { munmap(mapped, len); return sys_make_null(); }

    /* Store mmap info: we pack (addr, size) into a cons-like pair.
     * For simplicity, return the mmap as a string (readable). */
    char* copy = arena_allocate_string_with_header(arena, len);
    if (!copy) { munmap(mapped, len); return sys_make_null(); }
    memcpy(copy, mapped, len);
    copy[len] = '\0';
    munmap(mapped, len); /* Release the OS mapping — data is in arena now */

    eshkol_sysbuiltin_value_t v = {0, 0, 0, 0, 0};
    v.type = SYS_TYPE_HEAP_PTR;
    v.data = (uint64_t)copy;
    return v;
#else
    return sys_make_null();
#endif
}

static eshkol_sysbuiltin_value_t eshkol_builtin_file_munmap_v(eshkol_sysbuiltin_value_t addr_val) {
    /* The mmap was already copied to arena and released in file-mmap.
     * Arena memory is freed at shutdown. This is a no-op for cleanup symmetry. */
    (void)addr_val;
    return sys_make_bool(1);
}

/* ═══════════════════════════════════════════════════════════════════
 * number->string with radix
 * ═══════════════════════════════════════════════════════════════════ */

/* Raw version: takes int64 values directly from LLVM IR.
 * Avoids all struct passing ABI issues. Returns arena-allocated string. */
char* eshkol_number_to_string_radix_raw(int64_t n, int64_t r, void* arena) {
    if (r < 2 || r > 36 || !arena) return NULL;

    static const char digits[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    char buf[68];
    char* p = buf + sizeof(buf) - 1;
    *p = '\0';

    int neg = (n < 0);
    uint64_t val = neg ? (uint64_t)(-n) : (uint64_t)n;

    if (val == 0) {
        *--p = '0';
    } else {
        while (val > 0) {
            *--p = digits[val % (uint64_t)r];
            val /= (uint64_t)r;
        }
    }
    if (neg) *--p = '-';

    size_t len = strlen(p);
    char* result = arena_allocate_string_with_header(arena, len);
    if (!result) return NULL;
    memcpy(result, p, len + 1);
    return result;
}

/* ═══════════════════════════════════════════════════════════════════
 * ONNX Export
 * ═══════════════════════════════════════════════════════════════════ */

extern int eshkol_onnx_export(const char* path, const char** names,
                               const int64_t** dims, const int* ndims,
                               const double** data, const int64_t* totals,
                               int n_tensors);

/* onnx-export-tensor(path, tensor) → #t or #f
 * Export a single named tensor to ONNX format. */
static eshkol_sysbuiltin_value_t eshkol_builtin_onnx_export_tensor_v(
        eshkol_sysbuiltin_value_t path_val,
        eshkol_sysbuiltin_value_t tensor_val) {
    const char* path = sys_extract_string(path_val);
    if (!path || tensor_val.type != SYS_TYPE_HEAP_PTR) return sys_make_bool(0);
    if (!sys_require_capability("file-write")) return sys_make_bool(0);

    /* Extract tensor data */
    void* t = (void*)(uintptr_t)tensor_val.data;
    if (!t) return sys_make_bool(0);

    /* Read tensor fields (must match eshkol_tensor_t layout) */
    uint64_t* dimensions = *((uint64_t**)((char*)t + 0));
    uint64_t num_dims = *((uint64_t*)((char*)t + 8));
    int64_t* elements = *((int64_t**)((char*)t + 16));
    uint64_t total = *((uint64_t*)((char*)t + 24));

    if (!dimensions || !elements || total == 0) return sys_make_bool(0);

    /* Convert int64 element bit patterns to doubles */
    double* data = (double*)elements; /* same bit pattern */

    /* Convert uint64 dims to int64 for the ONNX export API */
    int64_t dims[8];
    int ndims = (int)(num_dims < 8 ? num_dims : 8);
    for (int i = 0; i < ndims; i++) dims[i] = (int64_t)dimensions[i];

    const char* name = "tensor";
    const char* names[] = { name };
    const int64_t* dims_ptrs[] = { dims };
    const int ndims_arr[] = { ndims };
    const double* data_ptrs[] = { data };
    const int64_t totals[] = { (int64_t)total };

    int rc = eshkol_onnx_export(path, names, dims_ptrs, ndims_arr, data_ptrs, totals, 1);
    return sys_make_bool(rc == 0);
}


/* SRET wrappers for system_builtins_net_data.c */
void eshkol_builtin_file_mmap(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_mmap_v(*a); }
void eshkol_builtin_file_munmap(sv_t* out, const sv_t* a) { *out = eshkol_builtin_file_munmap_v(*a); }
void eshkol_builtin_base64_encode_string(sv_t* out, const sv_t* a) { *out = eshkol_builtin_base64_encode_string_v(*a); }
void eshkol_builtin_base64_decode_string(sv_t* out, const sv_t* a) { *out = eshkol_builtin_base64_decode_string_v(*a); }
void eshkol_builtin_base64url_encode(sv_t* out, const sv_t* a) { *out = eshkol_builtin_base64url_encode_v(*a); }
void eshkol_builtin_base64url_decode(sv_t* out, const sv_t* a) { *out = eshkol_builtin_base64url_decode_v(*a); }
void eshkol_builtin_uuid_v4(sv_t* out) { *out = eshkol_builtin_uuid_v4_v(); }
void eshkol_builtin_constant_time_equal(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_constant_time_equal_v(*a, *b); }
void eshkol_builtin_sha256_file(sv_t* out, const sv_t* a) { *out = eshkol_builtin_sha256_file_v(*a); }
void eshkol_builtin_regex_compile(sv_t* out, const sv_t* a) { *out = eshkol_builtin_regex_compile_v(*a); }
void eshkol_builtin_regex_free(sv_t* out, const sv_t* a) { *out = eshkol_builtin_regex_free_v(*a); }
void eshkol_builtin_regex_match(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_regex_match_v(*a, *b, 0); }
void eshkol_builtin_regex_match_p(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_regex_match_v(*a, *b, 1); }
void eshkol_builtin_regex_match_groups(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_regex_match_groups_v(*a, *b); }
void eshkol_builtin_regex_split(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_regex_split_v(*a, *b); }
void eshkol_builtin_diff_lines(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_diff_lines_v(*a, *b); }
void eshkol_builtin_fuzzy_match(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c, const sv_t* d) { *out = eshkol_builtin_fuzzy_match_v(*a, *b, *c, *d); }
void eshkol_builtin_semver_parse(sv_t* out, const sv_t* a) { *out = eshkol_builtin_semver_parse_v(*a); }
void eshkol_builtin_semver_compare(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_semver_compare_v(*a, *b); }
void eshkol_builtin_semver_satisfies(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_semver_satisfies_v(*a, *b); }
void eshkol_builtin_make_pipe(sv_t* out) { *out = eshkol_builtin_make_pipe_v(); }
void eshkol_builtin_fd_write(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_fd_write_v(*a, *b); }
void eshkol_builtin_make_line_reader(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_make_line_reader_v(*a, *b); }
void eshkol_builtin_line_reader_poll(sv_t* out, const sv_t* a) { *out = eshkol_builtin_line_reader_poll_v(*a); }
void eshkol_builtin_line_reader_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_line_reader_close_v(*a); }
void eshkol_builtin_fd_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_fd_close_v(*a); }
void eshkol_builtin_make_event_loop(sv_t* out, const sv_t* a) { *out = eshkol_builtin_make_event_loop_v(*a); }
void eshkol_builtin_event_loop_add_fd(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_event_loop_add_fd_v(*a, *b, *c); }
void eshkol_builtin_event_loop_remove_fd(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_event_loop_remove_fd_v(*a, *b); }
void eshkol_builtin_event_loop_poll(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_event_loop_poll_v(*a, *b); }
void eshkol_builtin_event_loop_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_event_loop_close_v(*a); }
void eshkol_builtin_event_loop_backend(sv_t* out) { *out = eshkol_builtin_event_loop_backend_v(); }
void eshkol_builtin_make_lru_cache(sv_t* out, const sv_t* a) { *out = eshkol_builtin_make_lru_cache_v(*a); }
void eshkol_builtin_lru_get(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_lru_get_v(*a, *b); }
void eshkol_builtin_lru_set(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_lru_set_v(*a, *b, *c); }
void eshkol_builtin_lru_has(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_lru_has_v(*a, *b); }
void eshkol_builtin_lru_delete(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_lru_delete_v(*a, *b); }
void eshkol_builtin_lru_clear(sv_t* out, const sv_t* a) { *out = eshkol_builtin_lru_clear_v(*a); }
void eshkol_builtin_lru_size(sv_t* out, const sv_t* a) { *out = eshkol_builtin_lru_size_v(*a); }
void eshkol_builtin_format_list(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_format_list_v(*a, *b); }
void eshkol_builtin_http_server_create(sv_t* out, const sv_t* a) { *out = eshkol_builtin_http_server_create_v(*a); }
void eshkol_builtin_http_server_port(sv_t* out, const sv_t* a) { *out = eshkol_builtin_http_server_port_v(*a); }
void eshkol_builtin_http_server_accept(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_http_server_accept_v(*a, *b, *c); }
void eshkol_builtin_http_server_respond(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c, const sv_t* d) { *out = eshkol_builtin_http_server_respond_v(*a, *b, *c, *d); }
void eshkol_builtin_http_server_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_http_server_close_v(*a); }
void eshkol_builtin_http_request(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c, const sv_t* d, const sv_t* e) { *out = eshkol_builtin_http_request_v(*a, *b, *c, *d, *e); }
void eshkol_builtin_websocket_connect(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_websocket_connect_v(*a, *b); }
void eshkol_builtin_websocket_send(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_websocket_send_v(*a, *b); }
void eshkol_builtin_websocket_send_binary(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_websocket_send_binary_v(*a, *b); }
void eshkol_builtin_websocket_receive(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_websocket_receive_v(*a, *b); }
void eshkol_builtin_websocket_close(sv_t* out, const sv_t* a) { *out = eshkol_builtin_websocket_close_v(*a); }
void eshkol_builtin_http_set_proxy(sv_t* out, const sv_t* a) { *out = eshkol_builtin_http_set_proxy_v(*a); }
void eshkol_builtin_http_set_tls_client_cert(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_http_set_tls_client_cert_v(*a, *b, *c); }
void eshkol_builtin_display_error(sv_t* out, const sv_t* a) { *out = eshkol_builtin_display_error_v(*a); }
void eshkol_builtin_string_ends_with(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_string_ends_with_v(*a, *b); }
void eshkol_builtin_string_index_of(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_string_index_of_v(*a, *b, *c); }
void eshkol_builtin_string_pad_left(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_string_pad_v(*a, *b, *c, 1); }
void eshkol_builtin_string_pad_right(sv_t* out, const sv_t* a, const sv_t* b, const sv_t* c) { *out = eshkol_builtin_string_pad_v(*a, *b, *c, 0); }
void eshkol_builtin_kb_save(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_kb_save_v(*a, *b); }
void eshkol_builtin_kb_load(sv_t* out, const sv_t* a) { *out = eshkol_builtin_kb_load_v(*a); }
void eshkol_builtin_tensor_token_estimate(sv_t* out, const sv_t* a) { *out = eshkol_builtin_tensor_token_estimate_v(*a); }
void eshkol_builtin_onnx_export_tensor(sv_t* out, const sv_t* a, const sv_t* b) { *out = eshkol_builtin_onnx_export_tensor_v(*a, *b); }
