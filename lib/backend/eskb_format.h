/**
 * @file eskb_format.h
 * @brief ESKB (Eshkol Bytecode) binary format specification.
 *
 * Section-based format with LEB128 variable-length encoding.
 * Designed for single-pass validation and qLLM weight loading.
 *
 * Layout:
 *   Header (16 bytes) → Section Table → Sections (CONST, CODE, META, SYMB)
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#ifndef ESKB_FORMAT_H
#define ESKB_FORMAT_H

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* ── Magic & Version ── */
#define ESKB_MAGIC   0x45534B42  /* "ESKB" */
/* The version a file is written with when it needs nothing newer, and the
 * newest version this build reads. A feature that changes what the running
 * VM must understand raises the version of the files that use it, and only
 * of those files: a program that uses no such feature keeps writing
 * ESKB_VERSION so older builds go on reading it. An older build rejects a
 * newer file by version, with its ordinary diagnostic, instead of executing
 * instructions it has no handler for.
 *
 * 3: two things a version 2 reader could not take. Packed-append native ids,
 *    emitted for a string or symbol literal longer than
 *    ESHKOL_VM_PACKED_LITERAL_PIECE_BYTES; and a function descriptor whose
 *    parameter field is a LEB128 code (0 = variadic, k + 1 = k fixed
 *    parameters) rather than version 2's single byte (255 = variadic), which
 *    cannot describe a procedure of 255 or more parameters. The field's
 *    encoding follows the FILE's version, so a module that needs either gets
 *    both; a module that needs neither keeps writing version 2 and older
 *    builds go on reading it. */
#define ESKB_VERSION 2
#define ESKB_VERSION_PACKED_APPEND 3
#define ESKB_VERSION_WIDE_ARITY 3
#define ESKB_VERSION_MAX 3
/* In-memory descriptor arity for a variadic function. */
#define ESKB_ARITY_VARIADIC (-2)
#define ESKB_ARITY_MAX ((1 << 20) - 1)

static inline int eskb_version_supported(uint32_t version) {
    return version >= ESKB_VERSION && version <= ESKB_VERSION_MAX;
}

/* ── Section IDs ── */
#define ESKB_SECTION_CONST  0  /* Constant pool */
#define ESKB_SECTION_CODE   1  /* Bytecode functions */
#define ESKB_SECTION_META   2  /* Debug info (optional) */
#define ESKB_SECTION_SYMB   3  /* Symbol/export table */
#define ESKB_SECTION_ENV    4  /* Top-level binding metadata (optional) */
#define ESKB_ENV_BOXED      1u
#define ESKB_ENV_TEMPORARY  2u
#define ESKB_SECTION_COUNT  4

/* ── Constant Types ── */
#define ESKB_CONST_NIL    0
#define ESKB_CONST_INT64  1
#define ESKB_CONST_F64    2
#define ESKB_CONST_BOOL   3
#define ESKB_CONST_STRING 6

/* ── Header Flags ── */
#define ESKB_FLAG_LITTLE_ENDIAN  0x01
#define ESKB_FLAG_DEBUG_INFO     0x02
/* ADR-0012 Stage 5: ESKB bytecode sections serialize portable values (LEB128 +
 * IEEE-754 + UTF-8), independent of the host's in-memory object header size
 * (8B ABI v1 vs 16B ABI v2). Bit 0x04 records producer ABI v2 provenance for
 * diagnostics; bits outside ESKB_FLAG_KNOWN_MASK are rejected by strict checks. */
#define ESKB_FLAG_OBJECT_ABI_V2  0x04
#define ESKB_FLAG_KNOWN_MASK     (ESKB_FLAG_LITTLE_ENDIAN | ESKB_FLAG_DEBUG_INFO | ESKB_FLAG_OBJECT_ABI_V2)

static inline int eskb_flags_valid(uint32_t flags) {
    return (flags & ~ESKB_FLAG_KNOWN_MASK) == 0;
}

/* ── Header (16 bytes, fixed) ── */
typedef struct {
    uint32_t magic;     /* ESKB_MAGIC */
    uint32_t version;   /* ESKB_VERSION */
    uint32_t flags;     /* ESKB_FLAG_* */
    uint32_t checksum;  /* CRC32 of everything after header */
} EskbHeader;

/* ── Section descriptor ── */
typedef struct {
    uint8_t  id;
    uint32_t size;  /* size in bytes of section payload */
} EskbSectionDesc;

/* ── Function descriptor (in-memory, not on-disk) ── */
typedef struct {
    char     name[128];
    int32_t  n_params;   /* fixed count, or ESKB_ARITY_VARIADIC */
    uint16_t n_locals;
    uint32_t n_upvalues;
    uint32_t code_offset;  /* offset into code array */
    uint32_t code_len;     /* number of instructions */
} EskbFuncDesc;

/*******************************************************************************
 * LEB128 Encoding/Decoding (unsigned)
 ******************************************************************************/

static inline int eskb_write_leb128(uint8_t* buf, uint64_t val) {
    int n = 0;
    do {
        uint8_t byte = val & 0x7F;
        val >>= 7;
        if (val) byte |= 0x80;
        buf[n++] = byte;
    } while (val);
    return n;
}

static inline int eskb_read_leb128(const uint8_t* buf, size_t buf_len, uint64_t* out) {
    *out = 0;
    int shift = 0;
    size_t n = 0;
    while (n < buf_len && n < 10) {
        uint8_t byte = buf[n];
        *out |= (uint64_t)(byte & 0x7F) << shift;
        n++;
        if (!(byte & 0x80)) return (int)n;
        shift += 7;
    }
    return -1; /* truncated or overflow */
}

/*******************************************************************************
 * CRC32 (simple implementation, no table lookup needed for small files)
 ******************************************************************************/

static inline uint32_t eskb_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFF;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int j = 0; j < 8; j++) {
            crc = (crc >> 1) ^ (0xEDB88320 & (-(crc & 1)));
        }
    }
    return ~crc;
}

/*******************************************************************************
 * Helpers for writing to a growable buffer
 ******************************************************************************/

typedef struct {
    uint8_t* data;
    size_t   len;
    size_t   cap;
    int      failed;
} EskbBuffer;

static inline void eskb_buf_init(EskbBuffer* b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->failed = 0;
}

static inline void eskb_buf_free(EskbBuffer* b) {
    free(b->data);
    eskb_buf_init(b);
}

static inline int eskb_buf_ensure(EskbBuffer* b, size_t extra) {
    if (b->failed || extra > SIZE_MAX - b->len) {
        b->failed = 1;
        return -1;
    }
    const size_t need = b->len + extra;
    if (need <= b->cap) return 0;
    size_t new_cap = b->cap ? b->cap : 4096;
    while (new_cap < need) new_cap = new_cap > SIZE_MAX / 2 ? need : new_cap * 2;
    uint8_t* nd = (uint8_t*)realloc(b->data, new_cap);
    if (!nd) {
        b->failed = 1;
        return -1;
    }
    b->data = nd; b->cap = new_cap;
    return 0;
}

static inline int eskb_buf_write(EskbBuffer* b, const void* src, size_t n) {
    if (eskb_buf_ensure(b, n) < 0) return -1;
    if (n) memcpy(b->data + b->len, src, n);
    b->len += n;
    return 0;
}

static inline int eskb_buf_write_u8(EskbBuffer* b, uint8_t v) {
    return eskb_buf_write(b, &v, 1);
}

static inline int eskb_buf_write_leb128(EskbBuffer* b, uint64_t val) {
    uint8_t tmp[10];
    int n = eskb_write_leb128(tmp, val);
    return eskb_buf_write(b, tmp, n);
}

static inline int eskb_buf_write_f64(EskbBuffer* b, double v) {
    return eskb_buf_write(b, &v, 8);
}

static inline int eskb_buf_write_i64(EskbBuffer* b, int64_t v) {
    return eskb_buf_write(b, &v, 8);
}

static inline int eskb_buf_write_string(EskbBuffer* b, const char* s, size_t len) {
    if (eskb_buf_write_leb128(b, len) < 0) return -1;
    return eskb_buf_write(b, s, len);
}

/*******************************************************************************
 * Helpers for reading from a buffer
 ******************************************************************************/

typedef struct {
    const uint8_t* data;
    size_t         len;
    size_t         pos;
} EskbReader;

static inline int eskb_reader_init(EskbReader* r, const uint8_t* data, size_t len) {
    r->data = data; r->len = len; r->pos = 0;
    return 0;
}

static inline int eskb_read_u8(EskbReader* r, uint8_t* out) {
    if (r->pos >= r->len) return -1;
    *out = r->data[r->pos++];
    return 0;
}

static inline int eskb_read_bytes(EskbReader* r, void* out, size_t n) {
    if (r->pos > r->len || n > r->len - r->pos) return -1;
    if (n > 0) memcpy(out, r->data + r->pos, n);
    r->pos += n;
    return 0;
}

static inline int eskb_read_leb(EskbReader* r, uint64_t* out) {
    if (r->pos >= r->len) return -1;
    int n = eskb_read_leb128(r->data + r->pos, r->len - r->pos, out);
    if (n < 0) return -1;
    r->pos += n;
    return 0;
}

static inline int eskb_read_f64(EskbReader* r, double* out) {
    return eskb_read_bytes(r, out, 8);
}

static inline int eskb_read_i64(EskbReader* r, int64_t* out) {
    return eskb_read_bytes(r, out, 8);
}

static inline int eskb_read_string(EskbReader* r, char* out, size_t max_len, size_t* actual_len) {
    uint64_t slen;
    if (!out || max_len == 0) return -1;
    if (eskb_read_leb(r, &slen) < 0) return -1;
    if (slen > max_len - 1) return -1;
    if (eskb_read_bytes(r, out, (size_t)slen) < 0) return -1;
    out[slen] = 0;
    if (actual_len) *actual_len = (size_t)slen;
    return 0;
}

#endif /* ESKB_FORMAT_H */
