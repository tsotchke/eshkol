/**
 * @file test_spirv_word_emitter.c
 * @brief Zero-dependency C99 verification suite for Eshkol's direct SPIR-V 1.3
 *        pure-Float64 binary word emitter (`spirv_word_emitter.h` / `.c`).
 *
 * Includes a faithful SPIR-V 1.3 binary interpreter to execute emitted words on
 * IEEE-754 doubles (verifying exp(100), sigmoid(-90), log, sin, cos, tanh, pow,
 * positional parameter order `(define (f a b) (- b a))`) plus adversarial
 * validator fuzz/crafted-input checks.
 */
#define _POSIX_C_SOURCE 200809L

#include "eshkol/backend/gpu_law_emitter.h"
#include "eshkol/backend/spirv_word_emitter.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static const char* kFallbackIronIceQuenchEsk =
    "(define (neohookean-iso-pressure J k_vol)\n"
    "  (* k_vol (- J 1.0) J))\n"
    "(define (tait-eos-pressure j_val stiffnessPa gamma)\n"
    "  (* stiffnessPa (- (expt (/ 1.0 j_val) gamma) 1.0)))\n";

static char* read_text_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long sz = ftell(f);
    if (sz <= 0 || sz > 4 * 1024 * 1024) { fclose(f); return NULL; }
    if (fseek(f, 0, SEEK_SET) != 0) { fclose(f); return NULL; }
    char* buf = (char*)malloc((size_t)sz + 1u);
    if (!buf) { fclose(f); return NULL; }
    size_t n = fread(buf, 1, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) { free(buf); return NULL; }
    buf[n] = '\0';
    return buf;
}

static int write_spv_file(const char* path, const uint32_t* words, size_t count) {
    FILE* f = fopen(path, "wb");
    if (!f) return 0;
    size_t n = fwrite(words, sizeof(uint32_t), count, f);
    int rc = fclose(f);
    return (n == count && rc == 0) ? 1 : 0;
}

static int find_spirv_val(char* out_path, size_t cap) {
    if (access("/opt/homebrew/bin/spirv-val", X_OK) == 0) {
        snprintf(out_path, cap, "/opt/homebrew/bin/spirv-val");
        return 1;
    }
    if (access("/usr/local/bin/spirv-val", X_OK) == 0) {
        snprintf(out_path, cap, "/usr/local/bin/spirv-val");
        return 1;
    }
    if (access("/usr/bin/spirv-val", X_OK) == 0) {
        snprintf(out_path, cap, "/usr/bin/spirv-val");
        return 1;
    }
    return 0;
}

static void assert_no_fconvert(const char* label, const uint32_t* words, size_t wc) {
    for (size_t i = 5u; i < wc; ) {
        uint32_t wcount = words[i] >> 16u;
        uint32_t op = words[i] & 0xFFFFu;
        if (op == 115u /* OpFConvert */) {
            fprintf(stderr, "FAIL [%s]: forbidden OpFConvert (f64->f32 downcast) at word %zu\n", label, i);
            assert(op != 115u);
        }
        i += wcount;
    }
}

static void check_spv_module(const char* label, const uint32_t* words, size_t wc,
                             const char* spv_val_bin, const char* tmp_path) {
    assert(words != NULL);
    assert(wc >= 32u);
    assert(words[0] == 0x07230203u); /* SPIR-V magic */
    assert(words[1] == 0x00010300u); /* SPIR-V 1.3 */
    assert(words[3] >= 20u);         /* bound */
    assert(words[4] == 0u);          /* reserved schema */

    assert_no_fconvert(label, words, wc);

    char err[256];
    int ok = eshkol_spirv_validate_words(words, wc, err, sizeof(err));
    if (!ok) {
        fprintf(stderr, "FAIL [%s]: validator rejected SPIR-V: %s\n", label, err);
        assert(ok);
    }

    if (spv_val_bin && tmp_path) {
        assert(write_spv_file(tmp_path, words, wc));
        char cmd[512];
        snprintf(cmd, sizeof(cmd), "'%s' --target-env vulkan1.1 '%s'", spv_val_bin, tmp_path);
        int rc = system(cmd);
        if (rc != 0) {
            fprintf(stderr, "FAIL [%s]: spirv-val failed (rc=%d) on %s\n", label, rc, tmp_path);
            assert(rc == 0);
        }
        (void)remove(tmp_path);
    }
}

/* ============================================================================
 * Faithful SPIR-V 1.3 Binary Interpreter for Functional f64 Verification
 * ============================================================================ */

typedef struct {
    int kind; /* 0=none, 1=f64, 2=u32, 3=i32, 4=bool, 5=v3u32, 6=frexp, 7=ptr */
    double f64;
    uint32_t u32;
    int32_t i32;
    int b;
    uint32_t v3[3];
    double frexp_sig;
    int32_t frexp_exp;
    int ptr_target; /* 0=gid, 1=ina, 2=inb, 3=out, 4=params_ident, 5=params_n, 6=params_op, 7=params_hasb, 100+k=local */
} SpvVal;

static double spv_exec_single(
    const uint32_t* words, size_t wc,
    double in_a, double in_b, double ident, uint32_t op_code, uint32_t has_b
) {
    uint32_t bound = words[3];
    SpvVal* vals = (SpvVal*)calloc((size_t)bound, sizeof(SpvVal));
    int* type_kind = (int*)calloc((size_t)bound, sizeof(int)); /* 1=f64, 2=u32, 3=i32, 4=bool */
    size_t* label_pos = (size_t*)calloc((size_t)bound, sizeof(size_t));
    double locals[32];
    memset(locals, 0, sizeof(locals));
    int next_local = 0;

    uint32_t var_gid = 0, var_ina = 0, var_inb = 0, var_out = 0, var_params = 0;
    size_t fn_entry = 0;

    /* Pass 1: parse decorations, types, constants, labels */
    for (size_t pos = 5u; pos < wc; ) {
        uint32_t iw = words[pos] >> 16u;
        uint32_t op = words[pos] & 0xFFFFu;
        if (op == 71u /* OpDecorate */) {
            uint32_t id = words[pos + 1u];
            uint32_t dec = words[pos + 2u];
            if (dec == 11u && iw >= 4u && words[pos + 3u] == 28u) var_gid = id;
            if (dec == 33u && iw >= 4u) {
                if (words[pos + 3u] == 0u) var_ina = id;
                if (words[pos + 3u] == 1u) var_inb = id;
                if (words[pos + 3u] == 2u) var_out = id;
            }
        } else if (op == 22u /* OpTypeFloat */ && words[pos + 2u] == 64u) {
            type_kind[words[pos + 1u]] = 1;
        } else if (op == 21u /* OpTypeInt */) {
            type_kind[words[pos + 1u]] = words[pos + 3u] ? 3 : 2;
        } else if (op == 20u /* OpTypeBool */) {
            type_kind[words[pos + 1u]] = 4;
        } else if (op == 59u /* OpVariable */) {
            uint32_t id = words[pos + 2u];
            uint32_t sc = words[pos + 3u];
            if (sc == 9u /* PushConstant */) var_params = id;
            if (sc == 7u /* Function */) {
                vals[id].kind = 7;
                vals[id].ptr_target = 100 + next_local++;
            }
        } else if (op == 43u /* OpConstant */) {
            uint32_t tid = words[pos + 1u];
            uint32_t id = words[pos + 2u];
            if (type_kind[tid] == 1) {
                uint64_t bits = (uint64_t)words[pos + 3u] | ((uint64_t)words[pos + 4u] << 32u);
                vals[id].kind = 1;
                memcpy(&vals[id].f64, &bits, sizeof(double));
            } else if (type_kind[tid] == 2) {
                vals[id].kind = 2;
                vals[id].u32 = words[pos + 3u];
            } else if (type_kind[tid] == 3) {
                vals[id].kind = 3;
                memcpy(&vals[id].i32, &words[pos + 3u], sizeof(int32_t));
            }
        } else if (op == 248u /* OpLabel */) {
            uint32_t lid = words[pos + 1u];
            label_pos[lid] = pos + iw;
            if (fn_entry == 0u) fn_entry = pos + iw;
        }
        pos += iw;
    }

    assert(fn_entry != 0u);
    vals[var_gid].kind = 7;    vals[var_gid].ptr_target = 0;
    vals[var_ina].kind = 7;    vals[var_ina].ptr_target = 1;
    vals[var_inb].kind = 7;    vals[var_inb].ptr_target = 2;
    vals[var_out].kind = 7;    vals[var_out].ptr_target = 3;
    vals[var_params].kind = 7; vals[var_params].ptr_target = 4;

    double out_val = NAN;
    size_t pc = fn_entry;
    int steps = 0;
    while (pc < wc && steps++ < 100000) {
        uint32_t iw = words[pc] >> 16u;
        uint32_t op = words[pc] & 0xFFFFu;
        if (op == 59u || op == 247u || op == 248u) { pc += iw; continue; }
        if (op == 253u /* OpReturn */ || op == 56u /* OpFunctionEnd */) break;
        if (op == 249u /* OpBranch */) { pc = label_pos[words[pc + 1u]]; continue; }
        if (op == 250u /* OpBranchConditional */) {
            pc = vals[words[pc + 1u]].b ? label_pos[words[pc + 2u]] : label_pos[words[pc + 3u]];
            continue;
        }
        if (op == 251u /* OpSwitch */) {
            uint32_t sel = vals[words[pc + 1u]].u32;
            uint32_t target = words[pc + 2u];
            for (uint32_t k = 3u; k < iw; k += 2u) {
                if (words[pc + k] == sel) { target = words[pc + k + 1u]; break; }
            }
            pc = label_pos[target];
            continue;
        }
        if (op == 65u /* OpAccessChain */) {
            uint32_t id = words[pc + 2u];
            int base_t = vals[words[pc + 3u]].ptr_target;
            vals[id].kind = 7;
            if (base_t == 4) {
                int32_t mem = vals[words[pc + 4u]].i32;
                vals[id].ptr_target = 4 + mem;
            } else {
                vals[id].ptr_target = base_t;
            }
        } else if (op == 61u /* OpLoad */) {
            uint32_t id = words[pc + 2u];
            int pt = vals[words[pc + 3u]].ptr_target;
            if (pt == 0) { vals[id].kind = 5; vals[id].v3[0] = 0u; vals[id].v3[1] = 0u; vals[id].v3[2] = 0u; }
            else if (pt == 1) { vals[id].kind = 1; vals[id].f64 = in_a; }
            else if (pt == 2) { vals[id].kind = 1; vals[id].f64 = in_b; }
            else if (pt == 4) { vals[id].kind = 1; vals[id].f64 = ident; }
            else if (pt == 5) { vals[id].kind = 2; vals[id].u32 = 1u; /* n = 1 */ }
            else if (pt == 6) { vals[id].kind = 2; vals[id].u32 = op_code; }
            else if (pt == 7) { vals[id].kind = 2; vals[id].u32 = has_b; }
            else if (pt >= 100) { vals[id].kind = 1; vals[id].f64 = locals[pt - 100]; }
        } else if (op == 62u /* OpStore */) {
            int pt = vals[words[pc + 1u]].ptr_target;
            double v = vals[words[pc + 2u]].f64;
            if (pt == 3) out_val = v;
            else if (pt >= 100) locals[pt - 100] = v;
        } else if (op == 81u /* OpCompositeExtract */) {
            uint32_t id = words[pc + 2u];
            SpvVal src = vals[words[pc + 3u]];
            uint32_t idx = words[pc + 4u];
            if (src.kind == 5) { vals[id].kind = 2; vals[id].u32 = src.v3[idx]; }
            else if (src.kind == 6) {
                if (idx == 0u) { vals[id].kind = 1; vals[id].f64 = src.frexp_sig; }
                else { vals[id].kind = 3; vals[id].i32 = src.frexp_exp; }
            }
        } else if (op == 110u /* OpConvertFToS */) {
            vals[words[pc + 2u]].kind = 3;
            vals[words[pc + 2u]].i32 = (int32_t)vals[words[pc + 3u]].f64;
        } else if (op == 111u /* OpConvertSToF */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = (double)vals[words[pc + 3u]].i32;
        } else if (op == 127u /* OpFNegate */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = -vals[words[pc + 3u]].f64;
        } else if (op == 129u /* OpFAdd */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = vals[words[pc + 3u]].f64 + vals[words[pc + 4u]].f64;
        } else if (op == 131u /* OpFSub */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = vals[words[pc + 3u]].f64 - vals[words[pc + 4u]].f64;
        } else if (op == 133u /* OpFMul */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = vals[words[pc + 3u]].f64 * vals[words[pc + 4u]].f64;
        } else if (op == 136u /* OpFDiv */) {
            vals[words[pc + 2u]].kind = 1;
            vals[words[pc + 2u]].f64 = vals[words[pc + 3u]].f64 / vals[words[pc + 4u]].f64;
        } else if (op == 128u /* OpIAdd */) {
            vals[words[pc + 2u]].kind = 3;
            vals[words[pc + 2u]].i32 = vals[words[pc + 3u]].i32 + vals[words[pc + 4u]].i32;
        } else if (op == 130u /* OpISub */) {
            vals[words[pc + 2u]].kind = 3;
            vals[words[pc + 2u]].i32 = vals[words[pc + 3u]].i32 - vals[words[pc + 4u]].i32;
        } else if (op == 195u /* OpShiftRightArithmetic */) {
            vals[words[pc + 2u]].kind = 3;
            vals[words[pc + 2u]].i32 = vals[words[pc + 3u]].i32 >> vals[words[pc + 4u]].i32;
        } else if (op == 167u /* OpLogicalAnd */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = vals[words[pc + 3u]].b && vals[words[pc + 4u]].b;
        } else if (op == 168u /* OpLogicalNot */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = !vals[words[pc + 3u]].b;
        } else if (op == 169u /* OpSelect */) {
            vals[words[pc + 2u]] = vals[words[pc + 3u]].b ? vals[words[pc + 4u]] : vals[words[pc + 5u]];
        } else if (op == 170u /* OpIEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].i32 == vals[words[pc + 4u]].i32);
        } else if (op == 171u /* OpINotEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].u32 != vals[words[pc + 4u]].u32);
        } else if (op == 174u /* OpUGreaterThanEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].u32 >= vals[words[pc + 4u]].u32);
        } else if (op == 180u /* OpFOrdEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].f64 == vals[words[pc + 4u]].f64);
        } else if (op == 184u /* OpFOrdLessThan */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].f64 < vals[words[pc + 4u]].f64);
        } else if (op == 186u /* OpFOrdGreaterThan */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].f64 > vals[words[pc + 4u]].f64);
        } else if (op == 188u /* OpFOrdLessThanEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].f64 <= vals[words[pc + 4u]].f64);
        } else if (op == 190u /* OpFOrdGreaterThanEqual */) {
            vals[words[pc + 2u]].kind = 4;
            vals[words[pc + 2u]].b = (vals[words[pc + 3u]].f64 >= vals[words[pc + 4u]].f64);
        } else if (op == 12u /* OpExtInst GLSL.std.450 */) {
            uint32_t id = words[pc + 2u];
            uint32_t eop = words[pc + 4u];
            if (eop == 4u /* FAbs */) { vals[id].kind = 1; vals[id].f64 = fabs(vals[words[pc + 5u]].f64); }
            else if (eop == 8u /* Floor */) { vals[id].kind = 1; vals[id].f64 = floor(vals[words[pc + 5u]].f64); }
            else if (eop == 31u /* Sqrt */) { vals[id].kind = 1; vals[id].f64 = sqrt(vals[words[pc + 5u]].f64); }
            else if (eop == 37u /* FMin */) { vals[id].kind = 1; vals[id].f64 = fmin(vals[words[pc + 5u]].f64, vals[words[pc + 6u]].f64); }
            else if (eop == 40u /* FMax */) { vals[id].kind = 1; vals[id].f64 = fmax(vals[words[pc + 5u]].f64, vals[words[pc + 6u]].f64); }
            else if (eop == 52u /* FrexpStruct */) {
                int ex = 0;
                double sig = frexp(vals[words[pc + 5u]].f64, &ex);
                vals[id].kind = 6; vals[id].frexp_sig = sig; vals[id].frexp_exp = (int32_t)ex;
            } else if (eop == 53u /* Ldexp */) {
                int32_t ex = vals[words[pc + 6u]].i32;
                assert(ex >= -1022 && ex <= 1024);
                vals[id].kind = 1; vals[id].f64 = ldexp(vals[words[pc + 5u]].f64, ex);
            } else {
                fprintf(stderr, "Unexpected GLSL.std.450 ext op %u\n", eop);
                assert(0);
            }
        } else {
            fprintf(stderr, "Unhandled SPIR-V opcode %u in test VM\n", op);
            assert(0);
        }
        pc += iw;
    }

    free(vals);
    free(type_kind);
    free(label_pos);
    return out_val;
}

static void assert_rel_close(const char* name, double got, double ref, double tol) {
    double scale = fmax(1.0e-300, fabs(ref));
    double err = fabs(got - ref) / scale;
    if (!(err <= tol) || !isfinite(got)) {
        fprintf(stderr, "FAIL [%s]: got=%.17g ref=%.17g rel_err=%.3e (tol=%.3e)\n",
                name, got, ref, err, tol);
        assert(err <= tol && isfinite(got));
    }
}

/* ============================================================================
 * Adversarial Validator Hardening Tests ([HIGH-6])
 * ============================================================================ */

static void test_validator_hardening(const uint32_t* valid_words, size_t valid_wc) {
    char err[256];

    /* 1. Crafted short-wc OOB on OpEntryPoint (wc=2 -> missing ID 2 & string) */
    {
        uint32_t bad[64];
        size_t n = 0;
        bad[n++] = 0x07230203u; bad[n++] = 0x00010300u; bad[n++] = 0u; bad[n++] = 16u; bad[n++] = 0u;
        bad[n++] = (2u << 16u) | 15u; /* truncated OpEntryPoint */
        bad[n++] = 5u;
        assert(eshkol_spirv_validate_words(bad, n, err, sizeof(err)) == 0);
    }

    /* 2. Crafted truncated OpLoad (wc=3) / OpSelect (wc=4) / OpSwitch odd wc (wc=4) */
    {
        uint32_t* copy = (uint32_t*)malloc(valid_wc * sizeof(uint32_t));
        assert(copy != NULL);
        /* Corrupt OpSwitch word count to an even-length payload (wc=4 -> (4-3)%2 != 0) */
        memcpy(copy, valid_words, valid_wc * sizeof(uint32_t));
        for (size_t i = 5u; i < valid_wc; ) {
            uint32_t wcount = copy[i] >> 16u;
            uint32_t op = copy[i] & 0xFFFFu;
            if (op == 251u /* OpSwitch */) {
                copy[i] = (4u << 16u) | 251u;
                assert(eshkol_spirv_validate_words(copy, i + 4u, err, sizeof(err)) == 0);
                break;
            }
            i += wcount;
        }
        /* Corrupt GLSL.std.450 literal string to non-NUL-terminated / wrong name */
        memcpy(copy, valid_words, valid_wc * sizeof(uint32_t));
        for (size_t i = 5u; i < valid_wc; ) {
            uint32_t wcount = copy[i] >> 16u;
            uint32_t op = copy[i] & 0xFFFFu;
            if (op == 11u /* OpExtInstImport */) {
                copy[i + wcount - 1u] = 0x58585858u; /* remove NUL terminator */
                assert(eshkol_spirv_validate_words(copy, valid_wc, err, sizeof(err)) == 0);
                copy[i + 2u] = 0x58534c47u; /* "GLSX.std.450" */
                copy[i + wcount - 1u] = 0x00000000u;
                assert(eshkol_spirv_validate_words(copy, valid_wc, err, sizeof(err)) == 0);
                break;
            }
            i += wcount;
        }
        /* Corrupt EntryPoint literal name "main" -> "maiX" */
        memcpy(copy, valid_words, valid_wc * sizeof(uint32_t));
        for (size_t i = 5u; i < valid_wc; ) {
            uint32_t wcount = copy[i] >> 16u;
            uint32_t op = copy[i] & 0xFFFFu;
            if (op == 15u /* OpEntryPoint */) {
                copy[i + 3u] = 0x5869616du; /* "maiX" */
                assert(eshkol_spirv_validate_words(copy, valid_wc, err, sizeof(err)) == 0);
                break;
            }
            i += wcount;
        }
        /* Inject unknown opcode (9999) before OpFunction -> must NOT default to cur_sec=8! */
        {
            uint32_t* ins = (uint32_t*)malloc((valid_wc + 2u) * sizeof(uint32_t));
            assert(ins != NULL);
            size_t fn_pos = 5u;
            while (fn_pos < valid_wc && (valid_words[fn_pos] & 0xFFFFu) != 54u) {
                fn_pos += (valid_words[fn_pos] >> 16u);
            }
            memcpy(ins, valid_words, fn_pos * sizeof(uint32_t));
            ins[fn_pos] = (1u << 16u) | 9999u;
            memcpy(ins + fn_pos + 1u, valid_words + fn_pos, (valid_wc - fn_pos) * sizeof(uint32_t));
            assert(eshkol_spirv_validate_words(ins, valid_wc + 1u, err, sizeof(err)) == 0);
            free(ins);
        }
        /* Inject OpFunction immediately followed by OpReturn (missing OpLabel) */
        {
            uint32_t* ins = (uint32_t*)malloc(valid_wc * sizeof(uint32_t));
            assert(ins != NULL);
            memcpy(ins, valid_words, valid_wc * sizeof(uint32_t));
            size_t fn_pos = 5u;
            while (fn_pos < valid_wc && (ins[fn_pos] & 0xFFFFu) != 54u) {
                fn_pos += (ins[fn_pos] >> 16u);
            }
            size_t lbl_pos = fn_pos + (ins[fn_pos] >> 16u);
            ins[lbl_pos] = (1u << 16u) | 253u; /* OpReturn where OpLabel must be */
            ins[lbl_pos + 1u] = (1u << 16u) | 56u; /* OpFunctionEnd */
            assert(eshkol_spirv_validate_words(ins, lbl_pos + 2u, err, sizeof(err)) == 0);
            free(ins);
        }
        /* Inject truncated OpLoad (wc=2) inside function body */
        {
            uint32_t* ins = (uint32_t*)malloc(valid_wc * sizeof(uint32_t));
            assert(ins != NULL);
            memcpy(ins, valid_words, valid_wc * sizeof(uint32_t));
            for (size_t i = 5u; i < valid_wc; ) {
                uint32_t wcount = ins[i] >> 16u;
                uint32_t op = ins[i] & 0xFFFFu;
                if (op == 61u /* OpLoad */) {
                    ins[i] = (2u << 16u) | 61u;
                    assert(eshkol_spirv_validate_words(ins, i + 2u, err, sizeof(err)) == 0);
                    break;
                }
                i += wcount;
            }
            free(ins);
        }
        free(copy);
    }
    printf("  OK validator hardening: short-wc OOB, literal strings, OpSwitch parity, CFG/label, unknown pre-fn opcodes rejected\n");
}

int main(int argc, char** argv) {
    const char* esk_path = (argc >= 2) ? argv[1] : NULL;
    char* file_src = esk_path ? read_text_file(esk_path) : NULL;
    const char* esk_src = file_src ? file_src : kFallbackIronIceQuenchEsk;

    char spv_val_bin[256];
    int has_spv_val = find_spirv_val(spv_val_bin, sizeof(spv_val_bin));

    EshkolSymArena arena;
    eshkol_sym_arena_init(&arena);

    /* 1. Neo-Hookean isotropic pressure directly from iron_ice_quench.esk */
    {
        const char* vars[2] = { "J", "k_vol" };
        EshkolSymNode* expr = NULL;
        assert(eshkol_sym_parse_esk_define(
            &arena, esk_src, "neohookean-iso-pressure", vars, 2u, &expr) == EWGSL_OK);
        assert(expr != NULL);

        uint32_t* words = NULL;
        size_t wc = 0u;
        assert(eshkol_spirv_emit_law_kernel_f64(expr, vars, 2u, &words, &wc) == EWGSL_OK);
        check_spv_module("neohookean-iso-pressure", words, wc,
                         has_spv_val ? spv_val_bin : NULL, "/tmp/eshkol_test_neohookean.spv");
        double got = spv_exec_single(words, wc, 0.92, 1.5e11, 0.0, 0u, 1u);
        double ref = 1.5e11 * (0.92 - 1.0) * 0.92;
        assert_rel_close("neohookean-iso-pressure", got, ref, 1e-13);
        printf("  OK neohookean-iso-pressure: %zu words, f64 exact (got=%.6e)\n", wc, got);
        eshkol_spirv_free(words);
    }

    /* 2. Tait EOS pressure directly from iron_ice_quench.esk (pure f64 pow!) */
    {
        const char* vars[3] = { "j_val", "stiffnessPa", "gamma" };
        EshkolSymNode* expr = NULL;
        assert(eshkol_sym_parse_esk_define(
            &arena, esk_src, "tait-eos-pressure", vars, 3u, &expr) == EWGSL_OK);
        assert(expr != NULL);

        uint32_t* words = NULL;
        size_t wc = 0u;
        assert(eshkol_spirv_emit_law_kernel_f64(expr, vars, 3u, &words, &wc) == EWGSL_OK);
        check_spv_module("tait-eos-pressure", words, wc,
                         has_spv_val ? spv_val_bin : NULL, "/tmp/eshkol_test_tait.spv");
        double got = spv_exec_single(words, wc, 0.95, 2.2e9, 7.0, 0u, 1u);
        double ref = 2.2e9 * (pow(1.0 / 0.95, 7.0) - 1.0);
        assert_rel_close("tait-eos-pressure", got, ref, 1e-12);
        printf("  OK tait-eos-pressure: %zu words, pure f64 pow verified (got=%.6e, ref=%.6e)\n", wc, got, ref);
        eshkol_spirv_free(words);
    }

    /* 3. Positional parameter mapping regression ([HIGH-7]): (define (f a b) (- b a)) */
    {
        const char* sub_src = "(define (f a b) (- b a))\n";
        const char* vars[2] = { "a", "b" };
        EshkolSymNode* expr = NULL;
        assert(eshkol_sym_parse_esk_define(&arena, sub_src, "f", vars, 2u, &expr) == EWGSL_OK);
        uint32_t* words = NULL;
        size_t wc = 0u;
        assert(eshkol_spirv_emit_law_kernel_f64(expr, vars, 2u, &words, &wc) == EWGSL_OK);
        check_spv_module("positional-f-a-b", words, wc,
                         has_spv_val ? spv_val_bin : NULL, "/tmp/eshkol_test_pos.spv");
        /* a = InA = 3.0, b = InB = 7.0 => (- b a) MUST be 7.0 - 3.0 = +4.0! */
        double got = spv_exec_single(words, wc, 3.0, 7.0, 0.0, 0u, 1u);
        assert_rel_close("positional (- b a)", got, 4.0, 1e-15);
        printf("  OK positional mapping (define (f a b) (- b a)): f(3, 7) = %.1f (exact)\n", got);
        eshkol_spirv_free(words);
    }

    /* 4. All supported AST ops (+ - * / neg abs sqrt exp log sin cos pow min max) in pure f64 */
    {
        const char* vars[2] = { "x", "y" };
        EshkolSymNode* vx = eshkol_sym_var(&arena, "x");
        EshkolSymNode* vy = eshkol_sym_var(&arena, "y");
        EshkolSymNode* c2 = eshkol_sym_const(&arena, 2.5);
        EshkolSymNode* t1 = eshkol_sym_unop(&arena, ESYM_ABS, eshkol_sym_unop(&arena, ESYM_NEG, vx));
        EshkolSymNode* t2 = eshkol_sym_unop(&arena, ESYM_SQRT, eshkol_sym_binop(&arena, ESYM_ADD, t1, c2));
        EshkolSymNode* t3 = eshkol_sym_unop(&arena, ESYM_EXP, eshkol_sym_unop(&arena, ESYM_SIN, vy));
        EshkolSymNode* t4 = eshkol_sym_unop(&arena, ESYM_LOG, eshkol_sym_binop(&arena, ESYM_MAX, t2, eshkol_sym_const(&arena, 1.0)));
        EshkolSymNode* t5 = eshkol_sym_unop(&arena, ESYM_COS, eshkol_sym_binop(&arena, ESYM_DIV, t4, t3));
        EshkolSymNode* t6 = eshkol_sym_binop(&arena, ESYM_POW, eshkol_sym_binop(&arena, ESYM_MIN, t2, t3), c2);
        EshkolSymNode* full = eshkol_sym_binop(&arena, ESYM_SUB, eshkol_sym_binop(&arena, ESYM_MUL, t5, t6), vy);

        uint32_t* words = NULL;
        size_t wc = 0u;
        assert(eshkol_spirv_emit_law_kernel_f64(full, vars, 2u, &words, &wc) == EWGSL_OK);
        check_spv_module("all-ops-ast", words, wc,
                         has_spv_val ? spv_val_bin : NULL, "/tmp/eshkol_test_allops.spv");
        double xv = -4.25, yv = 1.75;
        double got = spv_exec_single(words, wc, xv, yv, 0.0, 0u, 1u);
        double r2 = sqrt(fabs(-xv) + 2.5);
        double r3 = exp(sin(yv));
        double r4 = log(fmax(r2, 1.0));
        double ref = cos(r4 / r3) * pow(fmin(r2, r3), 2.5) - yv;
        assert_rel_close("all-ops-ast", got, ref, 1e-12);
        printf("  OK all-ops-ast: %zu words, pure f64 exact (got=%.12g)\n", wc, got);
        eshkol_spirv_free(words);
    }

    /* 5. Elementwise pure-f64 shader: exp(100), sigmoid(-90), log(1e-100), sin/cos/tanh! */
    {
        uint32_t* words = NULL;
        size_t wc = 0u;
        assert(eshkol_spirv_emit_elementwise_f64(&words, &wc) == EWGSL_OK);
        check_spv_module("elementwise-f64", words, wc,
                         has_spv_val ? spv_val_bin : NULL, "/tmp/eshkol_test_elem.spv");

        /* Verify OpSwitch (251) covering all 15 EshkolElementwiseOp opcodes */
        int found_switch15 = 0;
        for (size_t i = 5u; i < wc; ) {
            uint32_t wcount = words[i] >> 16u;
            uint32_t op = words[i] & 0xFFFFu;
            if (op == 251u && wcount == 33u) found_switch15 = 1;
            i += wcount;
        }
        assert(found_switch15 == 1);

        /* Pure f64 range & precision regressions ([HIGH-5] — impossible under f32!) */
        assert_rel_close("exp(100.0)",   spv_exec_single(words, wc, 100.0,  0.0, 0.0, 6u, 0u), exp(100.0),  1e-13);
        assert_rel_close("exp(-100.0)",  spv_exec_single(words, wc, -100.0, 0.0, 0.0, 6u, 0u), exp(-100.0), 1e-13);
        assert_rel_close("exp(700.0)",   spv_exec_single(words, wc, 700.0,  0.0, 0.0, 6u, 0u), exp(700.0),  1e-13);
        assert_rel_close("exp(-700.0)",  spv_exec_single(words, wc, -700.0, 0.0, 0.0, 6u, 0u), exp(-700.0), 1e-13);
        assert_rel_close("log(1e-100)",  spv_exec_single(words, wc, 1e-100, 0.0, 0.0, 7u, 0u), log(1e-100), 1e-13);
        assert_rel_close("log(1e100)",   spv_exec_single(words, wc, 1e100,  0.0, 0.0, 7u, 0u), log(1e100),  1e-13);
        assert_rel_close("log(2.5)",     spv_exec_single(words, wc, 2.5,    0.0, 0.0, 7u, 0u), log(2.5),    1e-14);
        assert_rel_close("sin(100.0)",   spv_exec_single(words, wc, 100.0,  0.0, 0.0, 8u, 0u), sin(100.0),  1e-13);
        assert_rel_close("cos(-100.0)",  spv_exec_single(words, wc, -100.0, 0.0, 0.0, 9u, 0u), cos(-100.0), 1e-13);
        assert_rel_close("tanh(1e-8)",   spv_exec_single(words, wc, 1e-8,   0.0, 0.0, 10u, 0u), tanh(1e-8), 1e-14);
        assert_rel_close("tanh(5.0)",    spv_exec_single(words, wc, 5.0,    0.0, 0.0, 10u, 0u), tanh(5.0),  1e-13);
        assert_rel_close("sigmoid(-90)", spv_exec_single(words, wc, -90.0,  0.0, 0.0, 12u, 0u), exp(-90.0) / (1.0 + exp(-90.0)), 1e-13);
        assert_rel_close("sigmoid(90)",  spv_exec_single(words, wc, 90.0,   0.0, 0.0, 12u, 0u), 1.0,        1e-15);
        printf("  OK elementwise-f64: %zu words, ZERO OpFConvert, exp(100)/sigmoid(-90)/log(1e±100)/sin/cos/tanh exact in f64!\n", wc);

        /* Adversarial validator tests */
        test_validator_hardening(words, wc);

        /* Negative test: corrupt magic & bound */
        words[0] = 0xDEADBEEFu;
        assert(eshkol_spirv_validate_words(words, wc, NULL, 0u) == 0);
        words[0] = 0x07230203u;
        words[3] = 5u;
        assert(eshkol_spirv_validate_words(words, wc, NULL, 0u) == 0);
        eshkol_spirv_free(words);
    }

    /* 6. Fail-closed rejections: closures, heap allocs, recursion, NaN/Inf, undeclared var */
    {
        uint32_t* w = NULL;
        size_t wc = 0u;
        const char* v1[1] = { "x" };
        EshkolSymNode* bad_cl = eshkol_sym_unop(&arena, ESYM_CLOSURE, eshkol_sym_var(&arena, "x"));
        assert(eshkol_spirv_emit_law_kernel_f64(bad_cl, v1, 1u, &w, &wc) == EWGSL_ERR_FORBIDDEN_GPU_OP);
        assert(w == NULL && wc == 0u);

        EshkolSymNode* bad_alloc = eshkol_sym_unop(&arena, ESYM_HEAP_ALLOC, eshkol_sym_var(&arena, "x"));
        assert(eshkol_spirv_emit_law_kernel_f64(bad_alloc, v1, 1u, &w, &wc) == EWGSL_ERR_FORBIDDEN_GPU_OP);

        EshkolSymNode* bad_rec = eshkol_sym_unop(&arena, ESYM_RECURSE, eshkol_sym_var(&arena, "x"));
        assert(eshkol_spirv_emit_law_kernel_f64(bad_rec, v1, 1u, &w, &wc) == EWGSL_ERR_FORBIDDEN_GPU_OP);

        EshkolSymNode* bad_nan = eshkol_sym_const(&arena, NAN);
        assert(eshkol_spirv_emit_law_kernel_f64(bad_nan, v1, 1u, &w, &wc) == EWGSL_ERR_NON_FINITE_CONST);

        EshkolSymNode* bad_inf = eshkol_sym_const(&arena, INFINITY);
        assert(eshkol_spirv_emit_law_kernel_f64(bad_inf, v1, 1u, &w, &wc) == EWGSL_ERR_NON_FINITE_CONST);

        EshkolSymNode* bad_var = eshkol_sym_var(&arena, "undeclared_z");
        assert(eshkol_spirv_emit_law_kernel_f64(bad_var, v1, 1u, &w, &wc) == EWGSL_ERR_INVALID_ARG);
    }

    eshkol_sym_arena_free(&arena);
    free(file_src);
    printf("PASS: direct SPIR-V 1.3 pure-Float64 word emitter & hardened validator verified!\n");
    return 0;
}
