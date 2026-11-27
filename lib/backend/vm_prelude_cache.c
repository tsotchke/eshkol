/**
 * @file vm_prelude_cache.c
 * @brief Prelude bytecode cache generator.
 *
 * When compiled standalone, generates vm_prelude_cache.h containing
 * the pre-compiled prelude bytecode as C arrays. This eliminates
 * the ~50ms prelude compilation on every REPL startup.
 *
 * SW-49: the one-liner this comment used to record here (`gcc -O2
 * -DGENERATE_PRELUDE_CACHE eshkol_vm.c -o gen_prelude -lm`) stopped linking
 * once this file's #include "eshkol_vm.c" below grew a transitive
 * dependency on the rest of the Eshkol runtime (arena/bignum/tensor/
 * image-io/GPU) that `-lm` alone cannot satisfy — and, separately, it names
 * the wrong translation unit: eshkol_vm.c on its own never defines this
 * file's GENERATE_PRELUDE_CACHE `main()`. Nobody had reason to notice: this
 * generator's only consumer is the Emscripten-built WASM REPL
 * (vm_wasm_repl.c), so no native build or ctest ever ran it, and the
 * committed lib/backend/vm_prelude_cache.h drifted 30 builtins stale behind
 * eshkol_vm.c's BUILTINS[] table before anyone regenerated it.
 *
 * Do not hand-copy a build line here again — it will drift the same way.
 * Build + regenerate:
 *   scripts/regenerate_vm_prelude_cache.sh
 * which builds this file through the real CMake target
 * (eshkol-vm-prelude-cache-gen, CMakeLists.txt, right after
 * eshkol-vm-standalone-test) so it always links against whatever
 * eshkol-static currently requires, on whatever platform, rather than a
 * frozen guess at it. `--check` verifies the committed header is current
 * without touching it (this is what ctest's vm_prelude_cache_is_current
 * runs); scripts/check_vm_prelude_cache_builtins.py runs the same
 * assertion build-free by diffing name lists as text, so CI catches a
 * missing builtin even on a docs-only PR that configures no build.
 *
 * Usage in vm_wasm_repl.c:
 *   #include "vm_prelude_cache.h"
 *   // Skip compile_and_run for prelude, load cached bytecode directly
 *
 * Copyright (C) Tsotchke Corporation. MIT License.
 */

/* Version 2 numeric stream: signed integers use zigzag ULEB128;
 * floating payloads use eight little-endian IEEE-754 bytes. */
#ifndef ESHKOL_PRELUDE_CODEC_INCLUDED
#define ESHKOL_PRELUDE_CODEC_INCLUDED
#include <stddef.h>
#include <float.h>
#include <stdint.h>
#include <string.h>

_Static_assert(sizeof(double) == 8 && FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
               "prelude cache requires IEEE-754 binary64");

static inline size_t prelude_put_integer(uint8_t out[10], int64_t value) {
    uint64_t bits = ((uint64_t)value << 1) ^ (uint64_t)-(value < 0);
    size_t n = 0;
    do {
        uint8_t byte = (uint8_t)(bits & 127u);
        bits >>= 7;
        out[n++] = (uint8_t)(byte | (bits ? 128u : 0u));
    } while (bits);
    return n;
}

/* Reject truncated, overflowing and noncanonical encodings. */
static inline int prelude_get_integer(const uint8_t **cursor,
                                      const uint8_t *end, int64_t *value) {
    const uint8_t *p = *cursor;
    uint64_t bits = 0;
    for (unsigned i = 0; i < 10; ++i) {
        if (p == end) return 0;
        uint8_t b = *p++;
        if (i == 9 && b > 1) return 0;
        bits |= (uint64_t)(b & 127u) << (7 * i);
        if (!(b & 128u)) {
            if (i && b == 0) return 0;
            *value = (bits & 1) ? -1 - (int64_t)(bits >> 1) : (int64_t)(bits >> 1);
            *cursor = p;
            return 1;
        }
    }
    return 0;
}

static inline void prelude_put_float(uint8_t out[8], double value) {
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    for (unsigned i = 0; i < 8; ++i) out[i] = (uint8_t)(bits >> (8 * i));
}

static inline int prelude_get_float(const uint8_t **cursor,
                                    const uint8_t *end, double *value) {
    if ((size_t)(end - *cursor) < 8) return 0;
    uint64_t bits = 0;
    for (unsigned i = 0; i < 8; ++i) bits |= (uint64_t)(*cursor)[i] << (8 * i);
    memcpy(value, &bits, sizeof(bits));
    *cursor += 8;
    return 1;
}
#endif

#if defined(GENERATE_PRELUDE_CACHE) && !defined(ESHKOL_PRELUDE_CODEC_ONLY)

#if !defined(ESHKOL_VM_BUILDING_STDLIB_CACHE)
#error "GENERATE_PRELUDE_CACHE requires ESHKOL_VM_BUILDING_STDLIB_CACHE"
#endif

#define ESHKOL_VM_LIBRARY_MODE 1
#define ESHKOL_VM_NO_DISASM 1
#include "eshkol_vm.c"

/**
 * @brief Generator entry point (built only with -DGENERATE_PRELUDE_CACHE):
 *        compiles the canonical Eshkol prelude source
 *        (ESHKOL_VM_PRELUDE_SOURCE) into bytecode, then prints it as
 *        vm_prelude_cache.h C array literals (opcodes, operands, constant
 *        pool, local names) to stdout for the REPL to load precompiled at
 *        startup instead of recompiling the prelude every time.
 */
int main(void) {
    FuncChunk chunk; chunk_init_arrays(&chunk);
    vm_clear_compile_failure();
    emit_builtin_preamble(&chunk);

    /* Compile the canonical prelude — same string as the runtime sites in
     * eshkol_vm.c (they all #include "vm_prelude_source.h"). */
    src_ptr = ESHKOL_VM_PRELUDE_SOURCE;
    while (1) {
        skip_ws(); if (!*src_ptr) break;
        Node* expr = parse_sexp(); if (!expr) break;
        int lb = chunk.n_locals;
        compile_expr(&chunk, expr, 0);
        if (chunk.n_locals == lb) chunk_emit(&chunk, OP_POP, 0);
        free_node(expr);
    }

    /* The cache is the WASM VM's filesystem-free bootstrap. Include the
     * canonical stdlib dependency closure after the VM prelude so browser
     * execution exposes the same Scheme-level surface as desktop execution. */
    vm_compile_standard_library(&chunk);
    if (vm_compile_failed()) {
        fprintf(stderr, "ERROR: refusing to emit an incomplete VM prelude cache; "
                        "canonical stdlib compilation failed\n");
        chunk_free_arrays(&chunk);
        return 1;
    }

    /* Output as C header */
    printf("/* Auto-generated by vm_prelude_cache.c — DO NOT EDIT */\n");
    printf("#ifndef VM_PRELUDE_CACHE_H\n");
    printf("#define VM_PRELUDE_CACHE_H\n\n");
    printf("#include <math.h>\n\n");
    printf("#include <stdint.h>\n\n");

    /* Emit code array */
    printf("static const int prelude_code_len = %d;\n", chunk.code_len);
    printf("static const int prelude_n_locals = %d;\n", chunk.n_locals);
    printf("static const int prelude_n_constants = %d;\n", chunk.n_constants);
    printf("\nstatic const uint8_t prelude_ops[] = {\n    ");
    for (int i = 0; i < chunk.code_len; i++) {
        printf("%d", chunk.code[i].op);
        if (i < chunk.code_len - 1) {
            printf(",");
            printf((i + 1) % 20 == 0 ? "\n    " : " ");
        }
    }
    printf("\n};\n");

    printf("\n#define ESHKOL_VM_PRELUDE_COMPACT 2\n");
    printf("static const uint8_t prelude_operand_bytes[] = {\n");
    for (int i = 0; i < chunk.code_len; ++i) {
        uint8_t bytes[10];
        size_t n = prelude_put_integer(bytes, chunk.code[i].operand);
        for (size_t j = 0; j < n; ++j) printf("%u,", bytes[j]);
        if (i % 16 == 15) printf("\n");
    }
    printf("\n};\n");

    /* Emit constants: type + value */
    printf("\nstatic const uint8_t prelude_const_types[] = {\n    ");
    for (int i = 0; i < chunk.n_constants; i++) {
        printf("%d", chunk.constants[i].type);
        if (i < chunk.n_constants - 1) {
            printf(",");
            printf((i + 1) % 20 == 0 ? "\n    " : " ");
        }
    }
    printf("\n};\n");

    printf("\nstatic const uint8_t prelude_constant_bytes[] = {\n");
    for (int i = 0; i < chunk.n_constants; ++i) {
        uint8_t bytes[10];
        size_t n = 0;
        Value v = chunk.constants[i];
        if (v.type == VAL_FLOAT) {
            prelude_put_float(bytes, v.as.f);
            n = 8;
        } else if (v.type == VAL_INT || v.type == VAL_BOOL) {
            n = prelude_put_integer(bytes, v.as.i);
        } else {
            fprintf(stderr, "unsupported prelude constant type %d\n", v.type);
            chunk_free_arrays(&chunk);
            return 1;
        }
        for (size_t j = 0; j < n; ++j) printf("%u,", bytes[j]);
        if (i % 16 == 15) printf("\n");
    }
    printf("\n};\n");

    /* Binding provenance is deterministic compiler metadata, even when
     * instrumentation itself is disabled for bootstrap generation. */
    printf("\n#define ESHKOL_VM_PRELUDE_BINDING_IDS 1\n");
    printf("static const uint32_t prelude_binding_ids[] = {\n");
    for (int i = 0; i < chunk.n_locals; ++i)
        printf("    %u%s\n", chunk.locals[i].coverage_binding_id,
               i + 1 < chunk.n_locals ? "," : "");
    printf("};\n");

    /* Emit local names */
    printf("\nstatic const char* prelude_local_names[] = {\n");
    for (int i = 0; i < chunk.n_locals; i++) {
        printf("    \"%s\"", chunk.locals[i].name ? chunk.locals[i].name : "_");
        if (i < chunk.n_locals - 1) printf(",");
        printf("\n");
    }
    printf("};\n");

    printf("\n#endif /* VM_PRELUDE_CACHE_H */\n");

    chunk_free_arrays(&chunk);
    return 0;
}

#endif /* GENERATE_PRELUDE_CACHE */
