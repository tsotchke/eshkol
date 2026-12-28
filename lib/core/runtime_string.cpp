/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * Freestanding-safe string and UTF-8 runtime helpers.
 *
 * These helpers inspect Eshkol string headers, walk UTF-8 byte sequences, and
 * allocate substring results through the arena string allocator. They do not
 * depend on host files, environment state, process APIs, signals, or threads.
 */

#include <eshkol/eshkol.h>
#include <eshkol/core/unicode.h>
#include "arena_memory.h"

#include <cstddef>
#include <cstdint>
#include <cstring>

extern "C" {

// Stable hosted symbols used by the executable FFI/low-level language-surface
// conformance probe. Keeping them in the core runtime makes the extern-var and
// raw-pointer tests portable across every supported host linker.
uint64_t eshkol_runtime_ffi_surface_probe = 0;

const char* eshkol_runtime_ffi_surface_cstring(void) {
    return "ffi-surface";
}

const char* eshkol_runtime_ffi_surface_bytes(void) {
    static const char bytes[] = {'a', '\0', 'b', '\0'};
    return bytes;
}

/* The one string allocation of this file: a header-tagged buffer of
 * @p byte_len bytes plus the terminator (the allocator owns the header). */
static char* eshkol_string_buffer(void* arena, uint64_t byte_len) {
    return arena_allocate_string_with_header(static_cast<arena_t*>(arena), byte_len);
}

/* Decode one explicit-length UTF-8 scalar. Invalid input consumes one byte and
 * compares/folds as U+FFFD, matching the VM's bounded decoder without ever
 * reading past the caller-provided span. */
static uint32_t eshkol_utf8_decode_span(const char* data, int64_t len,
                                        int64_t* pos) {
    if (!data || !pos || *pos < 0 || *pos >= len) return 0xFFFDu;
    uint32_t cp = 0;
    const size_t width = eshkol_utf8_read_scalar(
        data + *pos, static_cast<size_t>(len - *pos), &cp);
    if (!width) { ++*pos; return 0xFFFDu; }
    *pos += static_cast<int64_t>(width);
    return cp;
}

static int eshkol_utf8_encode_scalar(uint32_t cp, char out[4]) {
    if (cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) cp = 0xFFFDu;
    if (cp < 0x80u) { out[0] = static_cast<char>(cp); return 1; }
    if (cp < 0x800u) {
        out[0] = static_cast<char>(0xC0u | (cp >> 6));
        out[1] = static_cast<char>(0x80u | (cp & 0x3Fu)); return 2;
    }
    if (cp < 0x10000u) {
        out[0] = static_cast<char>(0xE0u | (cp >> 12));
        out[1] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = static_cast<char>(0x80u | (cp & 0x3Fu)); return 3;
    }
    out[0] = static_cast<char>(0xF0u | (cp >> 18));
    out[1] = static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
    out[2] = static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
    out[3] = static_cast<char>(0x80u | (cp & 0x3Fu)); return 4;
}

extern "C" int eshkol_utf8_casefold_compare(const char* a, int64_t a_len,
                                              const char* b, int64_t b_len) {
    if (!a || !b || a_len < 0 || b_len < 0) {
        if (a == b && a_len == b_len) return 0;
        return a ? 1 : -1;
    }
    int64_t pa = 0, pb = 0;
    uint32_t fa[3], fb[3];
    int ia = 0, ib = 0, na = 0, nb = 0;
    while (true) {
        if (ia == na && pa < a_len) {
            const uint32_t cp = eshkol_utf8_decode_span(a, a_len, &pa);
            na = eshkol_unicode_casefold(cp, fa); ia = 0;
        }
        if (ib == nb && pb < b_len) {
            const uint32_t cp = eshkol_utf8_decode_span(b, b_len, &pb);
            nb = eshkol_unicode_casefold(cp, fb); ib = 0;
        }
        const int have_a = ia < na;
        const int have_b = ib < nb;
        if (!have_a || !have_b) return have_a ? 1 : (have_b ? -1 : 0);
        if (fa[ia] != fb[ib]) return fa[ia] < fb[ib] ? -1 : 1;
        ++ia; ++ib;
    }
}

extern "C" char* eshkol_utf8_casefold_string(void* arena, const char* data,
                                               int64_t byte_len) {
    if (!arena || !data || byte_len < 0) return nullptr;
    int64_t pos = 0;
    uint64_t required = 0;
    uint32_t folded[3];
    while (pos < byte_len) {
        const uint32_t cp = eshkol_utf8_decode_span(data, byte_len, &pos);
        const int count = eshkol_unicode_casefold(cp, folded);
        for (int i = 0; i < count; ++i) {
            char encoded[4];
            const int width = eshkol_utf8_encode_scalar(folded[i], encoded);
            if (required > UINT32_MAX - static_cast<uint64_t>(width)) return nullptr;
            required += static_cast<uint64_t>(width);
        }
    }
    char* result = eshkol_string_buffer(arena, required);
    if (!result) return nullptr;
    pos = 0;
    uint64_t out = 0;
    while (pos < byte_len) {
        const uint32_t cp = eshkol_utf8_decode_span(data, byte_len, &pos);
        const int count = eshkol_unicode_casefold(cp, folded);
        for (int i = 0; i < count; ++i) {
            char encoded[4];
            const int width = eshkol_utf8_encode_scalar(folded[i], encoded);
            std::memcpy(result + out, encoded, static_cast<size_t>(width));
            out += static_cast<uint64_t>(width);
        }
    }
    result[out] = '\0';
    return result;
}

/**
 * @brief Allocate a header-tagged string in @p arena holding @p len raw bytes
 *        copied from @p data (preserving embedded NUL bytes) plus a trailing NUL.
 */
char* eshkol_alloc_string_bytes(void* arena, const char* data, size_t len) {
    char* buf = eshkol_string_buffer(arena, (uint64_t)len);
    if (!buf) return nullptr;
    if (len > 0 && data) memcpy(buf, data, len);
    buf[len] = '\0';
    return buf;
}

/* Raising entry points, declared here to keep this translation unit's include
 * surface small (as runtime_tensor_alloc.cpp does). ABI-stable symbols. */
void eshkol_type_error_with_operand(const char* proc_name,
                                    const char* expected_type,
                                    const eshkol_tagged_value_t* actual);
extern void eshkol_runtime_fatal(eshkol_exception_type_t type, const char* fmt, ...);

/** Base type of a tagged value's type byte (TaggedValueCodegen::getBaseType). */
static uint8_t eshkol_string_base_type(uint8_t type) {
    return type >= 8 ? type : (uint8_t)(type & 0x0F);
}

/**
 * @brief `(make-string k [char])` (R7RS 6.7): a string of @p k copies of
 *        @p fill (a space when @p fill is NULL), the one implementation behind
 *        every native call site.
 *
 * @p k must be an exact non-negative integer and @p fill a character; anything
 * else raises a catchable type error naming make-string. The fill is written as
 * its UTF-8 encoding, so a non-ASCII character is repeated whole. A length whose
 * byte count the string header cannot hold raises a range error. The bytecode VM
 * applies the same rules and messages (vm_native.c, native 226).
 */
void* eshkol_make_string_checked(void* arena, const eshkol_tagged_value_t* k,
                                 const eshkol_tagged_value_t* fill) {
    if (!k || eshkol_string_base_type(k->type) != ESHKOL_VALUE_INT64 || k->data.int_val < 0) {
        eshkol_type_error_with_operand("make-string", "non-negative exact integer", k);
        return nullptr;
    }
    uint32_t cp = ' ';
    if (fill) {
        if (eshkol_string_base_type(fill->type) != ESHKOL_VALUE_CHAR ||
            fill->data.int_val < 0 || fill->data.int_val > 0x10FFFF ||
            (fill->data.int_val >= 0xD800 && fill->data.int_val <= 0xDFFF)) {
            eshkol_type_error_with_operand("make-string", "character", fill);
            return nullptr;
        }
        cp = static_cast<uint32_t>(fill->data.int_val);
    }
    char enc[4];
    uint64_t width;
    if (cp < 0x80) { enc[0] = (char)cp; width = 1; }
    else if (cp < 0x800) { enc[0] = (char)(0xC0 | (cp >> 6)); enc[1] = (char)(0x80 | (cp & 0x3F)); width = 2; }
    else if (cp < 0x10000) {
        enc[0] = (char)(0xE0 | (cp >> 12)); enc[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        enc[2] = (char)(0x80 | (cp & 0x3F)); width = 3;
    } else {
        enc[0] = (char)(0xF0 | (cp >> 18)); enc[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        enc[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); enc[3] = (char)(0x80 | (cp & 0x3F)); width = 4;
    }
    const uint64_t count = static_cast<uint64_t>(k->data.int_val);
    // The string header records the byte size (+1 for the terminator) in 32 bits.
    if (count > (UINT32_MAX - 1u) / width) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "make-string: length %llu is too large for a string",
                             static_cast<unsigned long long>(count));
        return nullptr;
    }
    const uint64_t byte_len = count * width;
    char* buf = eshkol_string_buffer(arena, byte_len);
    if (!buf) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR,
                             "make-string: cannot allocate a string of %llu bytes",
                             static_cast<unsigned long long>(byte_len));
        return nullptr;
    }
    if (width == 1) {
        std::memset(buf, enc[0], static_cast<size_t>(byte_len));
    } else {
        for (uint64_t i = 0; i < count; ++i) std::memcpy(buf + i * width, enc, width);
    }
    buf[byte_len] = '\0';
    return buf;
}

/** Copy a temporary C buffer into Eshkol's canonical header-tagged string shape. */
void* eshkol_runtime_copy_string(void* arena, const char* source) {
    if (!arena || !source) return nullptr;
    const uint64_t byte_len = static_cast<uint64_t>(std::strlen(source));
    char* result = eshkol_string_buffer(arena, byte_len);
    if (!result) return nullptr;
    std::memcpy(result, source, static_cast<std::size_t>(byte_len) + 1);
    return result;
}

/* Public byte-count for an Eshkol string. Reads the header size field, which
 * includes the trailing NUL, and falls back to strlen for raw C strings. */
static inline bool eshkol_string_inspect(const char* s, int64_t* out_byte_len) {
    if (!s) {
        *out_byte_len = 0;
        return false;
    }
    const eshkol_object_header_active_t* hdr =
        (const eshkol_object_header_active_t*)((const uint8_t*)s - ESHKOL_OBJECT_HEADER_SIZE);
    uint32_t raw_size = ESHKOL_GET_OBJ_SIZE(s);
    if (hdr->subtype == HEAP_SUBTYPE_STRING && raw_size > 0) {
        *out_byte_len = (int64_t)raw_size - 1;
        return true;
    }
    *out_byte_len = (int64_t)std::strlen(s);
    return false;
}

int64_t eshkol_string_byte_length(const char* s) {
    int64_t byte_len = 0;
    (void)eshkol_string_inspect(s, &byte_len);
    return byte_len;
}

/**
 * @brief Count the number of UTF-8 codepoints (characters) in an Eshkol string.
 *
 * Scans the byte range reported by eshkol_string_byte_length and counts every
 * byte that is not a UTF-8 continuation byte (top two bits != 10), i.e. every
 * lead byte of a codepoint.
 *
 * @param s  Eshkol/C string (may be null, which yields 0).
 * @return   Number of codepoints.
 */
/* Mutation/reclamation epoch for invalidating the thread-local UTF-8 cursor &
 * ASCII cache.
 *
 * Synchronization & lifetime contract:
 *   - Each thread owns its own `g_str_cache` table (`thread_local` on hosted
 *     builds; static on freestanding single-threaded builds), so cache entries
 *     are never shared across threads.
 *   - Only header-tagged arena strings (`HEAP_SUBTYPE_STRING`) are cached; raw
 *     non-arena C strings are never cached to prevent stale-address aliasing.
 *   - Every mutation (`string-set!`, `string-fill!`, `string-copy!`) and every
 *     arena reclamation path (`arena_pop_scope_internal`, `arena_reset`,
 *     `arena_destroy`) bumps `g_eshkol_string_cache_epoch` with release
 *     semantics *after* mutating or reclaiming memory, and cache lookups load
 *     the epoch with acquire semantics. This orders cache invalidation across
 *     same-thread program order and synchronized cross-thread handoffs (mutex,
 *     channel, thread join, or arena lock). Unsynchronized concurrent mutation
 *     and reading of the same string remains a caller data race and is not
 *     made race-free by an epoch counter alone. */
static volatile uint64_t g_eshkol_string_cache_epoch = 1;

void eshkol_string_invalidate_cache(void) {
    __atomic_fetch_add(&g_eshkol_string_cache_epoch, 1ULL, __ATOMIC_RELEASE);
}

#if defined(__STDC_HOSTED__) && (__STDC_HOSTED__ == 1)
#define ESHKOL_STR_CACHE_TLS thread_local
#else
#define ESHKOL_STR_CACHE_TLS
#endif

static constexpr int ESHKOL_STR_CACHE_SETS = 8;
static constexpr int ESHKOL_STR_CACHE_WAYS = 4;

struct eshkol_str_cache_entry_t {
    const char* ptr;
    int64_t byte_len;
    int64_t char_len;
    int64_t last_cp_idx;
    int64_t last_byte_off;
    uint64_t epoch;
    uint64_t last_use;
    uint8_t is_ascii;
};

static ESHKOL_STR_CACHE_TLS eshkol_str_cache_entry_t
    g_str_cache[ESHKOL_STR_CACHE_SETS][ESHKOL_STR_CACHE_WAYS] = {};
static ESHKOL_STR_CACHE_TLS uint64_t g_str_cache_clock = 0;

static inline int eshkol_str_cache_set_index(const char* s) {
    const uintptr_t p = reinterpret_cast<uintptr_t>(s);
    return static_cast<int>(((p >> 4) ^ (p >> 10)) & (ESHKOL_STR_CACHE_SETS - 1));
}

static inline eshkol_str_cache_entry_t* eshkol_str_cache_find(
    const char* s, int64_t byte_len, uint64_t epoch) {
    auto* set = g_str_cache[eshkol_str_cache_set_index(s)];
    for (int w = 0; w < ESHKOL_STR_CACHE_WAYS; ++w) {
        if (set[w].ptr == s && set[w].byte_len == byte_len && set[w].epoch == epoch) {
            set[w].last_use = ++g_str_cache_clock;
            return &set[w];
        }
    }
    return nullptr;
}

static inline eshkol_str_cache_entry_t* eshkol_str_cache_alloc(
    const char* s, int64_t byte_len, uint64_t epoch) {
    auto* set = g_str_cache[eshkol_str_cache_set_index(s)];
    int victim = 0;
    uint64_t oldest = UINT64_MAX;
    for (int w = 0; w < ESHKOL_STR_CACHE_WAYS; ++w) {
        if (set[w].epoch != epoch) {
            victim = w;
            break;
        }
        if (set[w].last_use < oldest) {
            oldest = set[w].last_use;
            victim = w;
        }
    }
    eshkol_str_cache_entry_t* e = &set[victim];
    e->ptr = s;
    e->byte_len = byte_len;
    e->char_len = -1;
    e->last_cp_idx = 0;
    e->last_byte_off = 0;
    e->epoch = epoch;
    e->last_use = ++g_str_cache_clock;
    e->is_ascii = 0;
    return e;
}

static inline int64_t eshkol_utf8_scan_and_classify(
    const char* s, int64_t byte_len, uint8_t* out_is_ascii) {
    uint8_t non_ascii = 0;
    int64_t count = 0;
    for (int64_t i = 0; i < byte_len; i++) {
        const uint8_t b = static_cast<uint8_t>(s[i]);
        non_ascii |= b;
        if ((b & 0xC0u) != 0x80u) count++;
    }
    *out_is_ascii = (non_ascii < 0x80u) ? 1 : 0;
    return count;
}

int64_t eshkol_utf8_strlen(const char* s) {
    int64_t byte_len = 0;
    const bool is_tagged = eshkol_string_inspect(s, &byte_len);
    if (byte_len <= 0) return 0;
    const uint64_t epoch = is_tagged
        ? __atomic_load_n(&g_eshkol_string_cache_epoch, __ATOMIC_ACQUIRE)
        : 0;
    if (is_tagged && byte_len >= 16) {
        if (auto* e = eshkol_str_cache_find(s, byte_len, epoch)) {
            if (e->char_len >= 0) return e->char_len;
        }
    }
    uint8_t is_ascii = 0;
    const int64_t count = eshkol_utf8_scan_and_classify(s, byte_len, &is_ascii);
    if (is_tagged && byte_len >= 16) {
        auto* e = eshkol_str_cache_find(s, byte_len, epoch);
        if (!e) e = eshkol_str_cache_alloc(s, byte_len, epoch);
        e->char_len = count;
        e->is_ascii = is_ascii;
    }
    return count;
}

/** Return the byte offset of codepoint index @p index, or -1 if out of range. */
int64_t eshkol_utf8_byte_offset(const char* s, int64_t index) {
    if (!s || index < 0) return -1;
    const int64_t byte_len = eshkol_string_byte_length(s);
    int64_t cp = 0;
    for (int64_t byte = 0; byte < byte_len; ) {
        if (cp == index) return byte;
        const unsigned char b = (unsigned char)s[byte];
        if ((b & 0x80u) == 0) byte += 1;
        else if ((b & 0xE0u) == 0xC0u) byte += 2;
        else if ((b & 0xF0u) == 0xE0u) byte += 3;
        else if ((b & 0xF8u) == 0xF0u) byte += 4;
        else byte += 1;
        if (byte > byte_len) byte = byte_len;
        cp++;
    }
    return cp == index ? byte_len : -1;
}

/* In-place native string-copy! can safely preserve aliases only when the
 * replacement has the same encoded byte extent as the destination run. The
 * VM owns a resizable VmString and supports width-changing replacements; the
 * native ABI exposes only char*, so reject those cases rather than corrupting
 * UTF-8 or moving the terminator. */
int32_t eshkol_utf8_copy_bang(char* to, int64_t at, const char* from,
                              int64_t start, int32_t has_end, int64_t end) {
    if (!to || !from || at < 0 || start < 0) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "string-copy!: invalid index");
        return 0;
    }
    const int64_t to_len = eshkol_utf8_strlen(to);
    const int64_t from_len = eshkol_utf8_strlen(from);
    if (!has_end) end = from_len;
    if (end < start || at > to_len || end > from_len) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "string-copy!: index out of range");
        return 0;
    }
    const int64_t n = end - start;
    if (n > to_len - at) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "string-copy!: destination too small");
        return 0;
    }
    const int64_t src_lo = eshkol_utf8_byte_offset(from, start);
    const int64_t src_hi = eshkol_utf8_byte_offset(from, end);
    const int64_t dst_lo = eshkol_utf8_byte_offset(to, at);
    const int64_t dst_hi = eshkol_utf8_byte_offset(to, at + n);
    if (src_lo < 0 || src_hi < src_lo || dst_lo < 0 || dst_hi < dst_lo) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "string-copy!: invalid UTF-8 index");
        return 0;
    }
    const int64_t src_bytes = src_hi - src_lo;
    if (src_bytes != dst_hi - dst_lo) {
        eshkol_runtime_fatal(ESHKOL_EXCEPTION_RANGE_ERROR,
                             "string-copy!: width-changing replacement unsupported by native ABI");
        return 0;
    }
    std::memmove(to + dst_lo, from + src_lo, (size_t)src_bytes);
    eshkol_string_invalidate_cache();
    return 1;
}

/** Find a byte-delimited substring and return its UTF-8 codepoint index. */
int64_t eshkol_utf8_index_of(const char* s, const char* sub) {
    if (!s || !sub) return -1;
    const int64_t s_len = eshkol_string_byte_length(s);
    const int64_t sub_len = eshkol_string_byte_length(sub);
    if (sub_len == 0) return 0;
    if (sub_len > s_len) return -1;
    for (int64_t byte = 0; byte <= s_len - sub_len; byte++) {
        if (std::memcmp(s + byte, sub, static_cast<std::size_t>(sub_len)) == 0) {
            int64_t chars = 0;
            for (int64_t i = 0; i < byte; i++) {
                if ((static_cast<unsigned char>(s[i]) & 0xC0u) != 0x80u) chars++;
            }
            return chars;
        }
    }
    return -1;
}

int32_t eshkol_utf8_contains(const char* s, const char* sub) {
    return eshkol_utf8_index_of(s, sub) >= 0 ? 1 : 0;
}

/** Linear, header-length-aware string->list. Fresh cells share the caller's
 * arena, so linking them cannot publish a pointer into a shorter-lived region.
 * The caller checks the string type before entering this runtime helper. */
void* eshkol_runtime_string_to_list(void* arena, const char* s) {
    const int64_t length = eshkol_string_byte_length(s);
    const auto* bytes = reinterpret_cast<const unsigned char*>(s);
    int64_t pos = 0;
    arena_tagged_cons_cell_t* head = nullptr;
    arena_tagged_cons_cell_t* tail = nullptr;
    while (pos < length) {
        const unsigned char lead = bytes[pos++];
        int64_t cp = 0xFFFD;
        int expected = 0;
        if (lead < 0x80) {
            cp = lead;
        } else if ((lead & 0xE0) == 0xC0) {
            cp = lead & 0x1F;
            expected = cp < 2 ? 0 : 1;  // Reject C0/C1 overlong leads.
        } else if ((lead & 0xF0) == 0xE0) {
            cp = lead & 0x0F;
            expected = 2;
        } else if ((lead & 0xF8) == 0xF0) {
            cp = lead & 0x07;
            expected = 3;
        }
        if (expected > 0) {
            int consumed = 0;
            for (; consumed < expected && pos < length; ++consumed) {
                const unsigned char continuation = bytes[pos];
                if ((continuation & 0xC0) != 0x80) break;
                cp = (cp << 6) | (continuation & 0x3F);
                ++pos;
            }
            if (consumed != expected ||
                (expected == 1 && cp < 0x80) ||
                (expected == 2 && cp < 0x800) ||
                (expected == 3 && cp < 0x10000) ||
                (cp >= 0xD800 && cp <= 0xDFFF) || cp > 0x10FFFF) {
                cp = 0xFFFD;
            }
        } else if (lead >= 0x80 && (lead & 0xE0) == 0xC0 &&
                   (lead & 0x1F) < 2) {
            // Invalid two-byte lead; match VM's one-byte recovery step.
            cp = 0xFFFD;
        }
        auto* cell = arena_allocate_cons_with_header(static_cast<arena_t*>(arena));
        if (!cell) {
            eshkol_runtime_fatal(ESHKOL_EXCEPTION_ERROR, "string->list: allocation failed");
            return nullptr;
        }
        std::memset(cell, 0, sizeof(*cell));
        cell->car.type = ESHKOL_VALUE_CHAR;
        cell->car.data.int_val = cp;
        cell->cdr.type = ESHKOL_VALUE_NULL;
        if (tail) {
            tail->cdr.type = ESHKOL_VALUE_HEAP_PTR;
            tail->cdr.data.ptr_val = reinterpret_cast<uint64_t>(cell);
        } else head = cell;
        tail = cell;
    }
    return head;
}

/**
 * @brief Return the codepoint at UTF-8 character index `k` in string `s` (`string-ref` support).
 *
 * Walks byte-by-byte counting codepoint (lead-byte) boundaries until the k-th
 * one is reached, then decodes it. Runs in O(byte length), not O(1), since
 * UTF-8 codepoints are variable-width.
 *
 * @param s  Eshkol/C string (must be non-null).
 * @param k  Zero-based codepoint index.
 * @return   The codepoint at index k, or -1 if `s` is null, `k` is negative, or `k` is out of range.
 */
int64_t eshkol_utf8_ref(const char* s, int64_t k) {
    if (!s || k < 0) return -1;
    int64_t byte_len = 0;
    const bool is_tagged = eshkol_string_inspect(s, &byte_len);
    if (k >= byte_len) return -1;

    if (k == 0) {
        const unsigned char b0 = static_cast<unsigned char>(s[0]);
        if (b0 < 0x80u) return static_cast<int64_t>(b0);
        int64_t i0 = 0;
        return static_cast<int64_t>(eshkol_utf8_decode_span(s, byte_len, &i0));
    }

    int64_t cp_idx = 0;
    int64_t i = 0;
    eshkol_str_cache_entry_t* cache = nullptr;
    if (is_tagged && byte_len >= 16) {
        const uint64_t epoch = __atomic_load_n(&g_eshkol_string_cache_epoch, __ATOMIC_ACQUIRE);
        cache = eshkol_str_cache_find(s, byte_len, epoch);
        if (cache) {
            if (cache->is_ascii) {
                return static_cast<int64_t>(static_cast<unsigned char>(s[k]));
            }
            if (cache->char_len >= 0 && k >= cache->char_len) {
                return -1;
            }
            if (k >= cache->last_cp_idx && cache->last_byte_off <= byte_len) {
                cp_idx = cache->last_cp_idx;
                i = cache->last_byte_off;
            } else if (k < cache->last_cp_idx &&
                       (cache->last_cp_idx - k) < k &&
                       cache->last_byte_off <= byte_len) {
                cp_idx = cache->last_cp_idx;
                i = cache->last_byte_off;
                while (cp_idx > k && i > 0) {
                    --i;
                    while (i > 0 && (static_cast<uint8_t>(s[i]) & 0xC0u) == 0x80u) {
                        --i;
                    }
                    --cp_idx;
                }
            }
            if (cache->char_len < 0 &&
                ((k > cp_idx + 64) || (k < cp_idx && (cp_idx - k) > 64))) {
                uint8_t is_ascii = 0;
                cache->char_len = eshkol_utf8_scan_and_classify(s, byte_len, &is_ascii);
                cache->is_ascii = is_ascii;
                if (is_ascii) {
                    return static_cast<int64_t>(static_cast<unsigned char>(s[k]));
                }
                if (k >= cache->char_len) {
                    return -1;
                }
            }
        } else {
            cache = eshkol_str_cache_alloc(s, byte_len, epoch);
        }
    }

    while (i < byte_len && cp_idx < k) {
        const unsigned char b = static_cast<unsigned char>(s[i]);
        if (b < 0x80u) {
            i += 1;
        } else {
            (void)eshkol_utf8_decode_span(s, byte_len, &i);
        }
        cp_idx++;
    }
    if (i >= byte_len) return -1;
    if (cache) {
        cache->last_cp_idx = k;
        cache->last_byte_off = i;
    }
    const unsigned char cur = static_cast<unsigned char>(s[i]);
    if (cur < 0x80u) return static_cast<int64_t>(cur);
    return static_cast<int64_t>(eshkol_utf8_decode_span(s, byte_len, &i));
}

/**
 * @brief Extract the UTF-8 substring spanning codepoint indices [start, end) (`substring` support).
 *
 * Walks `s` codepoint-by-codepoint (via the local advance_one_codepoint
 * lambda, which mirrors decode_utf8_codepoint's lead-byte width logic without
 * decoding values) to find the byte offsets corresponding to `start` and
 * `end`, then copies that byte range into a new arena-allocated,
 * NUL-terminated HEAP_SUBTYPE_STRING buffer via
 * arena_allocate_string_with_header.
 *
 * @param s      Source Eshkol/C string.
 * @param start  Start codepoint index (inclusive).
 * @param end    End codepoint index (exclusive); must be >= start.
 * @param arena  Arena to allocate the result string from.
 * @return       A new arena-owned string, or null if `s`/`arena` is null or the range is invalid.
 */
char* eshkol_utf8_substring(const char* s, int64_t start, int64_t end, void* arena) {
    if (!s || !arena || start < 0 || end < start) return nullptr;

    int64_t byte_len_total = 0;
    const bool is_tagged = eshkol_string_inspect(s, &byte_len_total);
    if (is_tagged && byte_len_total >= 16) {
        const uint64_t epoch = __atomic_load_n(&g_eshkol_string_cache_epoch, __ATOMIC_ACQUIRE);
        if (auto* e = eshkol_str_cache_find(s, byte_len_total, epoch); e && e->is_ascii) {
            const int64_t s_off = start < byte_len_total ? start : byte_len_total;
            const int64_t e_off = end < byte_len_total ? end : byte_len_total;
            const int64_t blen = e_off - s_off;
            char* buf = eshkol_string_buffer(arena, (uint64_t)blen);
            if (buf) {
                std::memcpy(buf, s + s_off, (std::size_t)blen);
                buf[blen] = '\0';
            }
            return buf;
        }
    }
    auto advance_one_codepoint = [&](int64_t& i) {
        if (i >= byte_len_total) return;
        const unsigned char b = (unsigned char)s[i];
        if ((b & 0x80) == 0) {
            i += 1;
        } else if ((b & 0xE0) == 0xC0) {
            i += 2;
        } else if ((b & 0xF0) == 0xE0) {
            i += 3;
        } else if ((b & 0xF8) == 0xF0) {
            i += 4;
        } else {
            i += 1;
        }
        if (i > byte_len_total) i = byte_len_total;
    };

    int64_t i = 0;
    int64_t cp_idx = 0;
    while (i < byte_len_total && cp_idx < start) {
        advance_one_codepoint(i);
        cp_idx++;
    }
    const int64_t start_off = i;
    while (i < byte_len_total && cp_idx < end) {
        advance_one_codepoint(i);
        cp_idx++;
    }

    const int64_t byte_len = i - start_off;
    char* buf = eshkol_string_buffer(arena, (uint64_t)byte_len);
    if (buf) {
        std::memcpy(buf, s + start_off, (std::size_t)byte_len);
        buf[byte_len] = '\0';
    }
    return buf;
}

/**
 * @brief Validate that @p len bytes at @p bytes form a well-formed RFC 3629
 *        UTF-8 sequence.
 *
 * Rejects lone continuation bytes, overlong encodings, UTF-16 surrogates
 * (U+D800..U+DFFF), codepoints above U+10FFFF, and truncated multi-byte
 * sequences. Permits U+0000 so length-tracked Scheme strings with embedded
 * NUL characters stay valid.
 *
 * @return 1 if valid UTF-8, 0 otherwise.
 */
int32_t eshkol_utf8_is_valid(const uint8_t* bytes, int64_t len) {
    if (len < 0) return 0;
    if (len == 0) return 1;
    if (!bytes) return 0;
    int64_t i = 0;
    while (i < len) {
        uint8_t b0 = bytes[i];
        if (b0 < 0x80u) {
            i += 1;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            if ((b1 & 0xC0u) != 0x80u) return 0;
            i += 2;
        } else if (b0 == 0xE0u) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            if (b1 < 0xA0u || b1 > 0xBFu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if ((b0 >= 0xE1u && b0 <= 0xECu) || (b0 >= 0xEEu && b0 <= 0xEFu)) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xEDu) {
            if (i + 2 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            if (b1 < 0x80u || b1 > 0x9Fu || (b2 & 0xC0u) != 0x80u) return 0;
            i += 3;
        } else if (b0 == 0xF0u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            uint8_t b3 = bytes[i + 3];
            if (b1 < 0x90u || b1 > 0xBFu ||
                (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 >= 0xF1u && b0 <= 0xF3u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            uint8_t b3 = bytes[i + 3];
            if ((b1 & 0xC0u) != 0x80u ||
                (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else if (b0 == 0xF4u) {
            if (i + 3 >= len) return 0;
            uint8_t b1 = bytes[i + 1];
            uint8_t b2 = bytes[i + 2];
            uint8_t b3 = bytes[i + 3];
            if (b1 < 0x80u || b1 > 0x8Fu ||
                (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0;
            i += 4;
        } else {
            return 0;
        }
    }
    return 1;
}

}  // extern "C"
