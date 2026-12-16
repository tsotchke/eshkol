/**
 * @file eshkol-gpu-emit.c
 * @brief Zero-LLVM standalone Eshkol GPU Law Compiler CLI.
 *
 * Usage:
 *   eshkol-gpu-emit [--gpu-sf64] [--emit-wgsl P] [--emit-sse1-wgsl P]
 *                   [--emit-metal P] [--emit-cuda P] [--emit-vulkan P]
 *                   [--emit-spirv P] [--emit-c99-law P] <input.esk>
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "eshkol/backend/gpu_law_emitter.h"
#include "eshkol/backend/spirv_word_emitter.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <sys/types.h>
#endif

#define ESHKOL_GPU_EMIT_MAX_BYTES (64u * 1024u * 1024u)

static char* read_all(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
#ifdef _WIN32
    struct __stat64 st;
    if (_fstat64(_fileno(f), &st) != 0 || (st.st_mode & _S_IFMT) != _S_IFREG) {
        (void)fclose(f);
        return NULL;
    }
#else
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || !S_ISREG(st.st_mode)) {
        (void)fclose(f);
        return NULL;
    }
#endif
    if (st.st_size <= 0 || (uint64_t)st.st_size > (uint64_t)ESHKOL_GPU_EMIT_MAX_BYTES) {
        (void)fclose(f);
        return NULL;
    }
    size_t sz = (size_t)st.st_size;
    char* b = (char*)malloc(sz + 1u);
    if (!b) {
        (void)fclose(f);
        return NULL;
    }
    size_t n = fread(b, 1, sz, f);
    int read_err = ferror(f);
    int close_rc = fclose(f);
    if (read_err || close_rc != 0 || n != sz) {
        free(b);
        return NULL;
    }
    b[n] = '\0';
    return b;
}

static int emit_target(const EshkolMpmKernelSpec* spec, const char* path,
                       EshkolWgslStatus (*fn)(const EshkolMpmKernelSpec*, EshkolWgslBuf*)) {
    if (!path) return 1;
    EshkolWgslBuf buf;
    eshkol_wgsl_buf_init(&buf);
    EshkolWgslStatus st = fn(spec, &buf);
    if (st != EWGSL_OK) {
        fprintf(stderr, "eshkol-gpu-emit: emission failed for %s (status=%d)\n", path, (int)st);
        eshkol_wgsl_buf_free(&buf);
        return 0;
    }
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "eshkol-gpu-emit: cannot write %s\n", path);
        eshkol_wgsl_buf_free(&buf);
        return 0;
    }
    size_t expected = buf.len;
    size_t n = fwrite(buf.data, 1, expected, f);
    int write_err = ferror(f);
    int close_rc = fclose(f);
    eshkol_wgsl_buf_free(&buf);
    if (write_err || close_rc != 0 || n != expected) {
        fprintf(stderr, "eshkol-gpu-emit: failed writing %s\n", path);
        return 0;
    }
    return 1;
}

static int emit_spirv_target(const EshkolMpmKernelSpec* spec, const char* path) {
    if (!path) return 1;
    uint32_t* words = NULL;
    size_t word_count = 0u;
    static const char* const kIsoVars[2] = { "J", "k_vol" };
    EshkolWgslStatus st = spec->iso_pressure_expr
        ? eshkol_spirv_emit_law_kernel_f64(spec->iso_pressure_expr, kIsoVars, 2u, &words, &word_count)
        : eshkol_spirv_emit_elementwise_f64(&words, &word_count);
    if (st != EWGSL_OK || !words || word_count < 5u) {
        fprintf(stderr, "eshkol-gpu-emit: SPIR-V emission failed for %s (status=%d)\n", path, (int)st);
        eshkol_spirv_free(words);
        return 0;
    }
    char err_msg[256];
    if (!eshkol_spirv_validate_words(words, word_count, err_msg, sizeof(err_msg))) {
        fprintf(stderr, "eshkol-gpu-emit: emitted SPIR-V failed validation: %s\n", err_msg);
        eshkol_spirv_free(words);
        return 0;
    }
    FILE* f = fopen(path, "wb");
    if (!f) {
        fprintf(stderr, "eshkol-gpu-emit: cannot write %s\n", path);
        eshkol_spirv_free(words);
        return 0;
    }
    size_t n = fwrite(words, sizeof(uint32_t), word_count, f);
    int write_err = ferror(f);
    int close_rc = fclose(f);
    eshkol_spirv_free(words);
    if (write_err || close_rc != 0 || n != word_count) {
        fprintf(stderr, "eshkol-gpu-emit: failed writing SPIR-V %s\n", path);
        return 0;
    }
    return 1;
}

static int is_emit_opt(const char* arg) {
    return strcmp(arg, "--emit-wgsl") == 0 ||
           strcmp(arg, "--emit-sse1-wgsl") == 0 ||
           strcmp(arg, "--emit-metal") == 0 ||
           strcmp(arg, "--emit-cuda") == 0 ||
           strcmp(arg, "--emit-vulkan") == 0 ||
           strcmp(arg, "--emit-spirv") == 0 ||
           strcmp(arg, "--emit-c99-law") == 0;
}

int main(int argc, char** argv) {
    const char *in_path = NULL, *wgsl = NULL, *sse1 = NULL, *metal = NULL, *cuda = NULL, *vk = NULL, *spirv = NULL, *c99 = NULL;
    int use_sf64 = 0;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--gpu-sf64") == 0) {
            use_sf64 = 1;
        } else if (is_emit_opt(argv[i])) {
            if (i + 1 >= argc) {
                fprintf(stderr, "eshkol-gpu-emit: missing path argument for %s\n", argv[i]);
                return 2;
            }
            const char* opt = argv[i];
            const char* val = argv[++i];
            if (strcmp(opt, "--emit-wgsl") == 0) wgsl = val;
            else if (strcmp(opt, "--emit-sse1-wgsl") == 0) sse1 = val;
            else if (strcmp(opt, "--emit-metal") == 0) metal = val;
            else if (strcmp(opt, "--emit-cuda") == 0) cuda = val;
            else if (strcmp(opt, "--emit-vulkan") == 0) vk = val;
            else if (strcmp(opt, "--emit-spirv") == 0) spirv = val;
            else if (strcmp(opt, "--emit-c99-law") == 0) c99 = val;
        } else if (argv[i][0] != '-') {
            if (in_path) {
                fprintf(stderr, "eshkol-gpu-emit: unexpected extra positional argument '%s'\n", argv[i]);
                return 2;
            }
            in_path = argv[i];
        } else {
            fprintf(stderr, "eshkol-gpu-emit: unknown option %s\n", argv[i]);
            return 2;
        }
    }
    if (!in_path) {
        fprintf(stderr, "Usage: %s [--gpu-sf64] [--emit-wgsl|--emit-sse1-wgsl|--emit-metal|--emit-cuda|--emit-vulkan|--emit-spirv|--emit-c99-law PATH] <input.esk>\n", argv[0]);
        return 2;
    }
    char* src = read_all(in_path);
    if (!src) { fprintf(stderr, "eshkol-gpu-emit: cannot read %s\n", in_path); return 1; }
    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);
    EshkolMpmKernelSpec spec;
    EshkolWgslStatus st = eshkol_mpm_spec_from_esk(&arena, src, use_sf64 ? EMPM_PREC_SF64 : EMPM_PREC_F32, &spec);
    free(src);
    if (st != EWGSL_OK) {
        fprintf(stderr, "eshkol-gpu-emit: fail-closed rejection of %s (status=%d)\n", in_path, (int)st);
        eshkol_sym_arena_free(&arena);
        return 1;
    }
    int ok = emit_target(&spec, wgsl, eshkol_emit_mpm_wgsl)
          && emit_target(&spec, sse1, eshkol_emit_mpm_sse1_wgsl)
          && emit_target(&spec, metal, eshkol_emit_mpm_metal)
          && emit_target(&spec, cuda, eshkol_emit_mpm_cuda)
          && emit_target(&spec, vk, eshkol_emit_mpm_vulkan_glsl)
          && emit_spirv_target(&spec, spirv)
          && emit_target(&spec, c99, eshkol_emit_mpm_c99);
    eshkol_sym_arena_free(&arena);
    return ok ? 0 : 1;
}
