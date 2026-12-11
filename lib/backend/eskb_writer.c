/**
 * @file eskb_writer.c
 * @brief Serialize compiled bytecode to .eskb binary format.
 *
 * Included by the production VM and standalone weight assembler. The production
 * bytecode path calls eskb_write_file() through eshkol_vm.c.
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

#include "eskb_format.h"
#include "eshkol/backend/vm_limits.h"
#include <stdio.h>
#include <stdlib.h>

/* Write a compiled function chunk to .eskb using the serialized instruction
 * and constant records declared below. */

typedef struct { uint8_t op; int32_t operand; } EskbInstr;
typedef struct {
    uint8_t type;  /* ESKB_CONST_* */
    union { int64_t i; double f; int b; } as;
    char str[256]; /* for string constants */
    int str_len;
} EskbConst;

typedef struct {
    const char* name;
    int32_t n_params;   /* fixed count, or ESKB_ARITY_VARIADIC */
    uint32_t n_locals;
    uint32_t n_upvalues;
    const EskbInstr* code;
    int code_len;
    int code_base;
} EskbFunctionDef;

int eskb_write_file_with_functions_and_env(const char* path,
                                           const EskbConst* constants,
                                           int n_constants,
                                           const EskbFunctionDef* functions,
                                           int n_functions,
                                           const char* source_file,
                                           const char* const* env_names,
                                           const uint8_t* env_flags,
                                           int n_env);

/* The version @p functions' code needs: 3 when any instruction is a
 * packed-append native call (a literal over one piece), else ESKB_VERSION. */
static uint32_t eskb_writer_version_for(const EskbFunctionDef* functions, int n_functions) {
    enum { ESKB_OP_NATIVE_CALL = 37 };
    for (int f = 0; f < n_functions; ++f) {
        const EskbFunctionDef* fn = &functions[f];
        for (int i = 0; i < fn->code_len; ++i) {
            if (!fn->code || fn->code[i].op != ESKB_OP_NATIVE_CALL) continue;
            const int32_t fid = fn->code[i].operand;
            if (fid >= ESHKOL_VM_PACKED_APPEND_FID_BASE &&
                fid < ESHKOL_VM_PACKED_APPEND_FID_LIMIT)
                return ESKB_VERSION_PACKED_APPEND;
        }
    }
    return ESKB_VERSION;
}

static int eskb_writer_operand_is_code_target(uint8_t op) {
    enum {
        ESKB_OP_JUMP = 28,
        ESKB_OP_JUMP_IF_FALSE = 29,
        ESKB_OP_LOOP = 30,
        ESKB_OP_PUSH_HANDLER = 57,
    };
    return op == ESKB_OP_JUMP ||
           op == ESKB_OP_JUMP_IF_FALSE ||
           op == ESKB_OP_LOOP ||
           op == ESKB_OP_PUSH_HANDLER;
}

static int eskb_write_instruction(EskbBuffer* b, uint8_t op, int32_t operand) {
    if (eskb_buf_write_u8(b, op) < 0) return -1;
    uint64_t zigzag = (uint64_t)((int64_t)operand << 1) ^
                      (uint64_t)((int64_t)operand >> 63);
    return eskb_buf_write_leb128(b, zigzag);
}

/* A version 2 descriptor stores the arity in one byte, 255 meaning variadic. */
static int eskb_function_arity_fits_v2(const EskbFunctionDef* fn) {
    return fn->n_params == ESKB_ARITY_VARIADIC ||
           (fn->n_params >= 0 && fn->n_params < 255);
}

static int eskb_write_function(EskbBuffer* code_buf,
                               const EskbFunctionDef* fn, uint32_t version) {
    if (!code_buf || !fn || !fn->name || !fn->name[0] ||
        !fn->code || fn->code_len <= 0) {
        return -1;
    }

    size_t name_len = strlen(fn->name);
    if (name_len > 255) return -1;
    if (eskb_buf_write_string(code_buf, fn->name, name_len) < 0) return -1;
    if (fn->n_params != ESKB_ARITY_VARIADIC &&
        (fn->n_params < 0 || fn->n_params > ESKB_ARITY_MAX)) return -1;
    if (version == ESKB_VERSION) {
        if (!eskb_function_arity_fits_v2(fn)) return -1;
        uint8_t arity = fn->n_params == ESKB_ARITY_VARIADIC ? 255 : (uint8_t)fn->n_params;
        if (eskb_buf_write_u8(code_buf, arity) < 0) return -1;
    } else {
        uint64_t code = fn->n_params == ESKB_ARITY_VARIADIC ? 0 : (uint64_t)fn->n_params + 1;
        if (eskb_buf_write_leb128(code_buf, code) < 0) return -1;
    }
    if (eskb_buf_write_leb128(code_buf, fn->n_locals) < 0) return -1;
    if (eskb_buf_write_leb128(code_buf, fn->n_upvalues) < 0) return -1;
    if (eskb_buf_write_leb128(code_buf, (uint64_t)fn->code_len) < 0) return -1;

    for (int i = 0; i < fn->code_len; i++) {
        int32_t operand = fn->code[i].operand;
        if (fn->code_base != 0 && eskb_writer_operand_is_code_target(fn->code[i].op)) {
            int32_t lo = fn->code_base;
            int32_t hi = fn->code_base + fn->code_len;
            if (operand < lo || operand >= hi) return -1;
            operand -= fn->code_base;
        }
        if (eskb_write_instruction(code_buf, fn->code[i].op, operand) < 0) return -1;
    }

    return 0;
}

/* Write a complete .eskb file */
int eskb_write_file_with_functions(const char* path,
                                   const EskbConst* constants,
                                   int n_constants,
                                   const EskbFunctionDef* functions,
                                   int n_functions,
                                   const char* source_file) {
    return eskb_write_file_with_functions_and_env(path, constants, n_constants,
                                                   functions, n_functions,
                                                   source_file, NULL, NULL, 0);
}

/* Optional compiler binding metadata.  This is deliberately a separate
 * section so old ESKB readers continue to reject only the unsupported eval
 * operation, while all pre-v1.4 images retain their byte-for-byte format. */
int eskb_write_file_with_functions_and_env(const char* path,
                                           const EskbConst* constants,
                                           int n_constants,
                                           const EskbFunctionDef* functions,
                                           int n_functions,
                                           const char* source_file,
                                           const char* const* env_names,
                                           const uint8_t* env_flags,
                                           int n_env) {
    if (!path || !constants || n_constants < 0 || !functions || n_functions <= 0) {
        return -1;
    }
    if (n_env < 0 || (n_env > 0 && (!env_names || (unsigned)n_env != functions[0].n_locals)))
        return -1;

    /* Build sections into buffers */

    /* Section 0: CONST */
    EskbBuffer const_buf;
    eskb_buf_init(&const_buf);
    eskb_buf_write_leb128(&const_buf, n_constants);
    for (int i = 0; i < n_constants; i++) {
        eskb_buf_write_u8(&const_buf, constants[i].type);
        switch (constants[i].type) {
        case ESKB_CONST_NIL:
            break; /* no data */
        case ESKB_CONST_INT64:
            eskb_buf_write_i64(&const_buf, constants[i].as.i);
            break;
        case ESKB_CONST_F64:
            eskb_buf_write_f64(&const_buf, constants[i].as.f);
            break;
        case ESKB_CONST_BOOL:
            eskb_buf_write_u8(&const_buf, constants[i].as.b ? 1 : 0);
            break;
        case ESKB_CONST_STRING:
            eskb_buf_write_string(&const_buf, constants[i].str, constants[i].str_len);
            break;
        default:
            eskb_buf_write_i64(&const_buf, constants[i].as.i);
            break;
        }
    }

    /* Section 1: CODE */
    EskbBuffer code_buf;
    eskb_buf_init(&code_buf);
    if (eskb_buf_write_leb128(&code_buf, (uint64_t)n_functions) < 0) {
        eskb_buf_free(&const_buf);
        eskb_buf_free(&code_buf);
        return -1;
    }
    /* One version for the file: raised by a packed-append literal, by a
     * procedure whose arity version 2 cannot describe, or by both. The
     * parameter field below follows this version, so the file is consistent
     * whichever feature raised it. */
    uint32_t version = eskb_writer_version_for(functions, n_functions);
    for (int i = 0; i < n_functions; i++)
        if (!eskb_function_arity_fits_v2(&functions[i])) version = ESKB_VERSION_WIDE_ARITY;
    for (int i = 0; i < n_functions; i++) {
        if (eskb_write_function(&code_buf, &functions[i], version) < 0) {
            eskb_buf_free(&const_buf);
            eskb_buf_free(&code_buf);
            return -1;
        }
    }

    /* Section 2: META (optional debug info) */
    EskbBuffer meta_buf;
    eskb_buf_init(&meta_buf);
    if (source_file) {
        size_t slen = strlen(source_file);
        eskb_buf_write_string(&meta_buf, source_file, slen);
    }

    EskbBuffer env_buf, payload;
    eskb_buf_init(&env_buf);
    eskb_buf_init(&payload);
    if (n_env > 0) {
        if (eskb_buf_write_leb128(&env_buf, (uint64_t)n_env) < 0) goto fail;
        for (int i = 0; i < n_env; i++) {
            const char* name = env_names[i];
            size_t len = name ? strlen(name) : 0;
            const unsigned flags = env_flags ? env_flags[i] : 0;
            if (!name || (flags & ~(ESKB_ENV_BOXED | ESKB_ENV_TEMPORARY)) ||
                eskb_buf_write_string(&env_buf, name, len) < 0 ||
                eskb_buf_write_u8(&env_buf, (uint8_t)flags) < 0)
                goto fail;
        }
    }

    /* Build section table */
    int n_sections = (source_file ? 1 : 0) + (n_env > 0 ? 1 : 0) + 2;

    /* Compute payload: section table + section data */
    if (const_buf.failed || code_buf.failed || meta_buf.failed) goto fail;
    eskb_buf_write_leb128(&payload, n_sections);

    /* Section descriptors */
    eskb_buf_write_u8(&payload, ESKB_SECTION_CONST);
    eskb_buf_write_leb128(&payload, const_buf.len);
    eskb_buf_write_u8(&payload, ESKB_SECTION_CODE);
    eskb_buf_write_leb128(&payload, code_buf.len);
    if (source_file) {
        eskb_buf_write_u8(&payload, ESKB_SECTION_META);
        eskb_buf_write_leb128(&payload, meta_buf.len);
    }
    if (n_env > 0) {
        eskb_buf_write_u8(&payload, ESKB_SECTION_ENV);
        eskb_buf_write_leb128(&payload, env_buf.len);
    }

    /* Section data */
    eskb_buf_write(&payload, const_buf.data, const_buf.len);
    eskb_buf_write(&payload, code_buf.data, code_buf.len);
    if (source_file) {
        eskb_buf_write(&payload, meta_buf.data, meta_buf.len);
    }
    if (n_env > 0) {
        eskb_buf_write(&payload, env_buf.data, env_buf.len);
    }

    /* Build header */
    EskbHeader hdr;
    hdr.magic = ESKB_MAGIC;
    hdr.version = version;
    hdr.flags = ESKB_FLAG_LITTLE_ENDIAN;
    if (payload.failed) goto fail;
    hdr.checksum = eskb_crc32(payload.data, payload.len);

    /* Write to file */
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open %s for writing\n", path);
        eskb_buf_free(&const_buf);
        eskb_buf_free(&code_buf);
        eskb_buf_free(&meta_buf);
        eskb_buf_free(&env_buf);
        eskb_buf_free(&payload);
        return -1;
    }
    int written = fwrite(&hdr, sizeof(hdr), 1, f) == 1 &&
                  fwrite(payload.data, 1, payload.len, f) == payload.len;
    if (fclose(f) != 0 || !written) goto fail;

    size_t total = sizeof(hdr) + payload.len;
    int total_code_len = 0;
    for (int i = 0; i < n_functions; i++) total_code_len += functions[i].code_len;
    fprintf(stderr, "[ESKB] Wrote %zu bytes to %s (%d functions, %d instructions, %d constants)\n",
           total, path, n_functions, total_code_len, n_constants);

    eskb_buf_free(&const_buf);
    eskb_buf_free(&code_buf);
    eskb_buf_free(&meta_buf);
    eskb_buf_free(&env_buf);
    eskb_buf_free(&payload);
    return 0;

fail:
    eskb_buf_free(&const_buf);
    eskb_buf_free(&code_buf);
    eskb_buf_free(&meta_buf);
    eskb_buf_free(&env_buf);
    eskb_buf_free(&payload);
    return -1;
}

int eskb_write_file(const char* path,
                    const EskbInstr* code, int code_len,
                    const EskbConst* constants, int n_constants,
                    const char* source_file) {
    EskbFunctionDef main_function;
    main_function.name = "main";
    main_function.n_params = 0;
    main_function.n_locals = 0;
    main_function.n_upvalues = 0;
    main_function.code = code;
    main_function.code_len = code_len;
    main_function.code_base = 0;
    return eskb_write_file_with_functions(path, constants, n_constants,
                                          &main_function, 1, source_file);
}
