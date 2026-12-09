/**
 * @file spirv_word_emitter.c
 * @brief Zero-dependency C99 direct SPIR-V 1.3 binary word emitter for Eshkol
 *        constitutive-law ASTs and Vulkan compute shaders (`gpu_vulkan.c`).
 *
 * Emits 100% pure native IEEE-754 `Float64` SPIR-V 1.3 arithmetic and
 * transcendentals (ZERO `f64 -> f32` downcasts), strict positional parameter
 * mapping, and a hardened structural/CFG/dominance binary validator.
 */

#include "eshkol/backend/spirv_word_emitter.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ============================================================================
 * SPIR-V 1.3 Specification Constants (Verified against Khronos Registry)
 * ============================================================================ */

#define SPV_MAGIC                  0x07230203u
#define SPV_VERSION_1_3            0x00010300u
#define SPV_GENERATOR_ESHKOL       0x00000000u

/* Opcodes */
#define SPV_OP_NAME                5u
#define SPV_OP_MEMBER_NAME         6u
#define SPV_OP_EXT_INST_IMPORT     11u
#define SPV_OP_EXT_INST            12u
#define SPV_OP_MEMORY_MODEL        14u
#define SPV_OP_ENTRY_POINT         15u
#define SPV_OP_EXECUTION_MODE      16u
#define SPV_OP_CAPABILITY          17u
#define SPV_OP_TYPE_VOID           19u
#define SPV_OP_TYPE_BOOL           20u
#define SPV_OP_TYPE_INT            21u
#define SPV_OP_TYPE_FLOAT          22u
#define SPV_OP_TYPE_VECTOR         23u
#define SPV_OP_TYPE_RUNTIME_ARRAY  29u
#define SPV_OP_TYPE_STRUCT         30u
#define SPV_OP_TYPE_POINTER        32u
#define SPV_OP_TYPE_FUNCTION       33u
#define SPV_OP_CONSTANT            43u
#define SPV_OP_FUNCTION            54u
#define SPV_OP_FUNCTION_END        56u
#define SPV_OP_VARIABLE            59u
#define SPV_OP_LOAD                61u
#define SPV_OP_STORE               62u
#define SPV_OP_ACCESS_CHAIN        65u
#define SPV_OP_DECORATE            71u
#define SPV_OP_MEMBER_DECORATE     72u
#define SPV_OP_COMPOSITE_CONSTRUCT 80u
#define SPV_OP_COMPOSITE_EXTRACT   81u
#define SPV_OP_CONVERT_FTOS        110u
#define SPV_OP_CONVERT_STOF        111u
#define SPV_OP_FCONVERT            115u
#define SPV_OP_BITCAST             124u
#define SPV_OP_FNEGATE             127u
#define SPV_OP_IADD                128u
#define SPV_OP_FADD                129u
#define SPV_OP_ISUB                130u
#define SPV_OP_FSUB                131u
#define SPV_OP_IMUL                132u
#define SPV_OP_FMUL                133u
#define SPV_OP_FDIV                136u
#define SPV_OP_LOGICAL_OR          166u
#define SPV_OP_LOGICAL_AND         167u
#define SPV_OP_LOGICAL_NOT         168u
#define SPV_OP_SELECT              169u
#define SPV_OP_IEQUAL              170u
#define SPV_OP_INOT_EQUAL          171u
#define SPV_OP_SGT                 173u
#define SPV_OP_UGTE                174u
#define SPV_OP_SGTE                175u
#define SPV_OP_SLT                 177u
#define SPV_OP_FORD_EQ             180u
#define SPV_OP_FORD_LT             184u
#define SPV_OP_FORD_GT             186u
#define SPV_OP_FORD_LTE            188u
#define SPV_OP_FORD_GTE            190u
#define SPV_OP_SHIFT_RIGHT_LOG     194u
#define SPV_OP_SHIFT_RIGHT_ARITH   195u
#define SPV_OP_SHIFT_LEFT_LOG      196u
#define SPV_OP_BITWISE_OR          197u
#define SPV_OP_BITWISE_AND         199u
#define SPV_OP_PHI                 245u
#define SPV_OP_SELECTION_MERGE     247u
#define SPV_OP_LABEL               248u
#define SPV_OP_BRANCH              249u
#define SPV_OP_BRANCH_CONDITIONAL  250u
#define SPV_OP_SWITCH              251u
#define SPV_OP_RETURN              253u

/* Capabilities */
#define SPV_CAP_SHADER             1u
#define SPV_CAP_FLOAT64            10u

/* Addressing / Memory models */
#define SPV_ADDR_LOGICAL           0u
#define SPV_MEM_GLSL450            1u

/* Execution models / modes */
#define SPV_EXEC_GLCOMPUTE         5u
#define SPV_MODE_LOCAL_SIZE        17u

/* Storage classes */
#define SPV_SC_INPUT               1u
#define SPV_SC_UNIFORM             2u
#define SPV_SC_FUNCTION            7u
#define SPV_SC_PUSH_CONSTANT       9u

/* Decorations */
#define SPV_DEC_BLOCK              2u
#define SPV_DEC_BUFFER_BLOCK       3u
#define SPV_DEC_ARRAY_STRIDE       6u
#define SPV_DEC_BUILTIN            11u
#define SPV_DEC_NON_WRITABLE       24u
#define SPV_DEC_NON_READABLE       25u
#define SPV_DEC_BINDING            33u
#define SPV_DEC_DESCRIPTOR_SET     34u
#define SPV_DEC_OFFSET             35u
#define SPV_DEC_NO_CONTRACTION     42u

/* BuiltIns */
#define SPV_BUILTIN_GLOBAL_INVOCATION_ID 28u

/* GLSL.std.450 extended instruction opcodes (all used ops natively support Float64!) */
#define GLSL_STD_450_FABS          4u
#define GLSL_STD_450_FLOOR         8u
#define GLSL_STD_450_SQRT          31u
#define GLSL_STD_450_FMIN          37u
#define GLSL_STD_450_FMAX          40u
#define GLSL_STD_450_FREXP_STRUCT  52u
#define GLSL_STD_450_LDEXP         53u

#define SPV_MAX_AST_DEPTH          128
#define SPV_MAX_F64_CONSTS         512
#define SPV_MAX_I32_CONSTS         64
#define SPV_MAX_VAL_BLOCKS         256

/* ============================================================================
 * Growable Word Buffer
 * ============================================================================ */

typedef struct {
    uint32_t* data;
    size_t len;
    size_t cap;
    int oom;
} SpvBuf;

static void spv_buf_init(SpvBuf* b) {
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = 0;
}

static void spv_buf_free(SpvBuf* b) {
    free(b->data);
    b->data = NULL;
    b->len = 0;
    b->cap = 0;
    b->oom = 0;
}

static int spv_buf_reserve(SpvBuf* b, size_t extra) {
    if (b->oom) return 0;
    if (extra > (SIZE_MAX / sizeof(uint32_t)) - b->len) {
        b->oom = 1;
        return 0;
    }
    size_t need = b->len + extra;
    if (need <= b->cap) return 1;
    size_t ncap = b->cap ? b->cap : 128u;
    while (ncap < need) {
        if (ncap > (SIZE_MAX / 2u)) {
            ncap = need;
            break;
        }
        ncap *= 2u;
    }
    uint32_t* p = (uint32_t*)realloc(b->data, ncap * sizeof(uint32_t));
    if (!p) {
        b->oom = 1;
        return 0;
    }
    b->data = p;
    b->cap = ncap;
    return 1;
}

static void spv_push(SpvBuf* b, uint32_t w) {
    if (!spv_buf_reserve(b, 1u)) return;
    b->data[b->len++] = w;
}

static void spv_push_words(SpvBuf* b, const uint32_t* ws, size_t n) {
    if (n == 0 || !spv_buf_reserve(b, n)) return;
    memcpy(b->data + b->len, ws, n * sizeof(uint32_t));
    b->len += n;
}

static uint32_t spv_op_word(uint32_t opcode, uint32_t word_count) {
    return (word_count << 16u) | (opcode & 0xFFFFu);
}

static uint32_t spv_str_word_count(const char* s) {
    size_t slen = strlen(s);
    return (uint32_t)((slen / 4u) + 1u);
}

static void spv_push_str(SpvBuf* b, const char* s) {
    size_t slen = strlen(s);
    uint32_t wc = spv_str_word_count(s);
    if (!spv_buf_reserve(b, wc)) return;
    for (uint32_t wi = 0; wi < wc; ++wi) {
        uint32_t word = 0u;
        for (uint32_t bi = 0; bi < 4u; ++bi) {
            size_t idx = (size_t)wi * 4u + (size_t)bi;
            if (idx < slen) {
                word |= ((uint32_t)(unsigned char)s[idx]) << (bi * 8u);
            }
        }
        b->data[b->len++] = word;
    }
}

/* ============================================================================
 * Module Builder (Canonical SPIR-V 1.3 Section Layout)
 * ============================================================================ */

typedef struct {
    uint64_t bits;
    uint32_t id;
} SpvF64Const;

typedef struct {
    int32_t val;
    uint32_t id;
} SpvI32Const;

typedef struct {
    SpvBuf caps_entry;
    SpvBuf debug;
    SpvBuf decs;
    SpvBuf types;
    SpvBuf fn_vars;
    SpvBuf fn_body;

    uint32_t next_id;

    /* Core module IDs */
    uint32_t id_glsl;
    uint32_t id_main;
    uint32_t id_entry_label;

    /* Types */
    uint32_t t_void;
    uint32_t t_fn_void;
    uint32_t t_bool;
    uint32_t t_u32;
    uint32_t t_i32;
    uint32_t t_f64;
    uint32_t t_v3u32;
    uint32_t t_frexp_f64;
    uint32_t t_ptr_in_v3u32;
    uint32_t t_rta_f64;
    uint32_t t_ina;
    uint32_t t_inb;
    uint32_t t_out;
    uint32_t t_ptr_u_ina;
    uint32_t t_ptr_u_inb;
    uint32_t t_ptr_u_out;
    uint32_t t_ptr_u_f64;
    uint32_t t_params;
    uint32_t t_ptr_pc_params;
    uint32_t t_ptr_pc_f64;
    uint32_t t_ptr_pc_u32;
    uint32_t t_ptr_fn_f64;

    /* Globals */
    uint32_t v_gid;
    uint32_t v_ina;
    uint32_t v_inb;
    uint32_t v_out;
    uint32_t v_params;

    /* Common constants */
    uint32_t c_u32_0;
    uint32_t c_i32_0;
    uint32_t c_i32_1;
    uint32_t c_i32_2;
    uint32_t c_i32_3;
    uint32_t c_f64_0;
    uint32_t c_f64_1;

    /* Dynamic deduplicated constants */
    SpvF64Const f64_consts[SPV_MAX_F64_CONSTS];
    size_t f64_const_count;
    SpvI32Const i32_consts[SPV_MAX_I32_CONSTS];
    size_t i32_const_count;

    /* Runtime input values loaded in body */
    uint32_t val_idx;
    uint32_t val_x;
    uint32_t val_y;
    uint32_t val_ident;
    uint32_t lbl_outer_merge;

    /* Explicit positional parameter binding (0->InA, 1->InB, 2->p.ident) */
    const char* var_slots[3];
    size_t var_slot_count;
    int strict_declared_vars;

    EshkolWgslStatus err;
} SpvModule;

static uint32_t spv_alloc_id(SpvModule* m) {
    return m->next_id++;
}

static void spv_emit_name(SpvModule* m, uint32_t id, const char* name) {
    uint32_t wc = 2u + spv_str_word_count(name);
    spv_push(&m->debug, spv_op_word(SPV_OP_NAME, wc));
    spv_push(&m->debug, id);
    spv_push_str(&m->debug, name);
}

static void spv_emit_member_name(SpvModule* m, uint32_t tid, uint32_t member, const char* name) {
    uint32_t wc = 3u + spv_str_word_count(name);
    spv_push(&m->debug, spv_op_word(SPV_OP_MEMBER_NAME, wc));
    spv_push(&m->debug, tid);
    spv_push(&m->debug, member);
    spv_push_str(&m->debug, name);
}

static void spv_emit_dec0(SpvModule* m, uint32_t id, uint32_t dec) {
    spv_push(&m->decs, spv_op_word(SPV_OP_DECORATE, 3u));
    spv_push(&m->decs, id);
    spv_push(&m->decs, dec);
}

static void spv_emit_dec1(SpvModule* m, uint32_t id, uint32_t dec, uint32_t lit) {
    spv_push(&m->decs, spv_op_word(SPV_OP_DECORATE, 4u));
    spv_push(&m->decs, id);
    spv_push(&m->decs, dec);
    spv_push(&m->decs, lit);
}

static void spv_emit_mdec0(SpvModule* m, uint32_t tid, uint32_t member, uint32_t dec) {
    spv_push(&m->decs, spv_op_word(SPV_OP_MEMBER_DECORATE, 4u));
    spv_push(&m->decs, tid);
    spv_push(&m->decs, member);
    spv_push(&m->decs, dec);
}

static void spv_emit_mdec1(SpvModule* m, uint32_t tid, uint32_t member, uint32_t dec, uint32_t lit) {
    spv_push(&m->decs, spv_op_word(SPV_OP_MEMBER_DECORATE, 5u));
    spv_push(&m->decs, tid);
    spv_push(&m->decs, member);
    spv_push(&m->decs, dec);
    spv_push(&m->decs, lit);
}

static uint32_t spv_const_u32(SpvModule* m, uint32_t v) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_CONSTANT, 4u));
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, id);
    spv_push(&m->types, v);
    return id;
}

static uint32_t spv_const_i32(SpvModule* m, int32_t v) {
    for (size_t i = 0; i < m->i32_const_count; ++i) {
        if (m->i32_consts[i].val == v) return m->i32_consts[i].id;
    }
    uint32_t id = spv_alloc_id(m);
    uint32_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    spv_push(&m->types, spv_op_word(SPV_OP_CONSTANT, 4u));
    spv_push(&m->types, m->t_i32);
    spv_push(&m->types, id);
    spv_push(&m->types, bits);
    if (m->i32_const_count < SPV_MAX_I32_CONSTS) {
        m->i32_consts[m->i32_const_count].val = v;
        m->i32_consts[m->i32_const_count].id = id;
        m->i32_const_count++;
    }
    return id;
}

static uint32_t spv_const_f64(SpvModule* m, double v) {
    if (!isfinite(v)) {
        m->err = EWGSL_ERR_NON_FINITE_CONST;
        return 0u;
    }
    uint64_t bits = 0u;
    memcpy(&bits, &v, sizeof(bits));
    for (size_t i = 0; i < m->f64_const_count; ++i) {
        if (m->f64_consts[i].bits == bits) return m->f64_consts[i].id;
    }
    uint32_t id = spv_alloc_id(m);
    uint32_t lo = (uint32_t)(bits & 0xFFFFFFFFull);
    uint32_t hi = (uint32_t)((bits >> 32u) & 0xFFFFFFFFull);
    spv_push(&m->types, spv_op_word(SPV_OP_CONSTANT, 5u));
    spv_push(&m->types, m->t_f64);
    spv_push(&m->types, id);
    spv_push(&m->types, lo);
    spv_push(&m->types, hi);
    if (m->f64_const_count < SPV_MAX_F64_CONSTS) {
        m->f64_consts[m->f64_const_count].bits = bits;
        m->f64_consts[m->f64_const_count].id = id;
        m->f64_const_count++;
    }
    return id;
}

static void spv_mod_init(SpvModule* m) {
    memset(m, 0, sizeof(*m));
    spv_buf_init(&m->caps_entry);
    spv_buf_init(&m->debug);
    spv_buf_init(&m->decs);
    spv_buf_init(&m->types);
    spv_buf_init(&m->fn_vars);
    spv_buf_init(&m->fn_body);
    m->next_id = 1u;
    m->err = EWGSL_OK;

    /* Reserve core IDs */
    m->id_glsl = spv_alloc_id(m);
    m->id_main = spv_alloc_id(m);
    m->v_gid = spv_alloc_id(m);

    /* 1. Capabilities: Shader + Float64 (pure f64, no f32 downcast, no Int64 required) */
    spv_push(&m->caps_entry, spv_op_word(SPV_OP_CAPABILITY, 2u));
    spv_push(&m->caps_entry, SPV_CAP_SHADER);
    spv_push(&m->caps_entry, spv_op_word(SPV_OP_CAPABILITY, 2u));
    spv_push(&m->caps_entry, SPV_CAP_FLOAT64);

    /* 2. ExtInstImport "GLSL.std.450" */
    {
        const char* ext = "GLSL.std.450";
        uint32_t wc = 2u + spv_str_word_count(ext);
        spv_push(&m->caps_entry, spv_op_word(SPV_OP_EXT_INST_IMPORT, wc));
        spv_push(&m->caps_entry, m->id_glsl);
        spv_push_str(&m->caps_entry, ext);
    }

    /* 3. MemoryModel Logical GLSL450 */
    spv_push(&m->caps_entry, spv_op_word(SPV_OP_MEMORY_MODEL, 3u));
    spv_push(&m->caps_entry, SPV_ADDR_LOGICAL);
    spv_push(&m->caps_entry, SPV_MEM_GLSL450);

    /* 4. EntryPoint GLCompute %main "main" %gl_GlobalInvocationID */
    {
        const char* ep = "main";
        uint32_t wc = 4u + spv_str_word_count(ep);
        spv_push(&m->caps_entry, spv_op_word(SPV_OP_ENTRY_POINT, wc));
        spv_push(&m->caps_entry, SPV_EXEC_GLCOMPUTE);
        spv_push(&m->caps_entry, m->id_main);
        spv_push_str(&m->caps_entry, ep);
        spv_push(&m->caps_entry, m->v_gid);
    }

    /* 5. ExecutionMode %main LocalSize 256 1 1 */
    spv_push(&m->caps_entry, spv_op_word(SPV_OP_EXECUTION_MODE, 6u));
    spv_push(&m->caps_entry, m->id_main);
    spv_push(&m->caps_entry, SPV_MODE_LOCAL_SIZE);
    spv_push(&m->caps_entry, 256u);
    spv_push(&m->caps_entry, 1u);
    spv_push(&m->caps_entry, 1u);

    /* Scalar & vector types */
    m->t_void = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_VOID, 2u));
    spv_push(&m->types, m->t_void);

    m->t_fn_void = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_FUNCTION, 3u));
    spv_push(&m->types, m->t_fn_void);
    spv_push(&m->types, m->t_void);

    m->t_bool = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_BOOL, 2u));
    spv_push(&m->types, m->t_bool);

    m->t_u32 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_INT, 4u));
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, 32u);
    spv_push(&m->types, 0u);

    m->t_i32 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_INT, 4u));
    spv_push(&m->types, m->t_i32);
    spv_push(&m->types, 32u);
    spv_push(&m->types, 1u);

    m->t_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_FLOAT, 3u));
    spv_push(&m->types, m->t_f64);
    spv_push(&m->types, 64u);

    m->t_v3u32 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_VECTOR, 4u));
    spv_push(&m->types, m->t_v3u32);
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, 3u);

    /* Struct { double significand; int32 exponent; } for GLSL.std.450 FrexpStruct */
    m->t_frexp_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_STRUCT, 4u));
    spv_push(&m->types, m->t_frexp_f64);
    spv_push(&m->types, m->t_f64);
    spv_push(&m->types, m->t_i32);

    m->t_ptr_in_v3u32 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_in_v3u32);
    spv_push(&m->types, SPV_SC_INPUT);
    spv_push(&m->types, m->t_v3u32);

    spv_push(&m->types, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->types, m->t_ptr_in_v3u32);
    spv_push(&m->types, m->v_gid);
    spv_push(&m->types, SPV_SC_INPUT);
    spv_emit_dec1(m, m->v_gid, SPV_DEC_BUILTIN, SPV_BUILTIN_GLOBAL_INVOCATION_ID);

    /* RuntimeArray<double> with ArrayStride 8 */
    m->t_rta_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_RUNTIME_ARRAY, 3u));
    spv_push(&m->types, m->t_rta_f64);
    spv_push(&m->types, m->t_f64);
    spv_emit_dec1(m, m->t_rta_f64, SPV_DEC_ARRAY_STRIDE, 8u);

    /* Buffer structs: InA (binding 0), InB (binding 1), Out (binding 2) */
    m->t_ina = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_STRUCT, 3u));
    spv_push(&m->types, m->t_ina);
    spv_push(&m->types, m->t_rta_f64);
    spv_emit_dec0(m, m->t_ina, SPV_DEC_BUFFER_BLOCK);
    spv_emit_mdec0(m, m->t_ina, 0u, SPV_DEC_NON_WRITABLE);
    spv_emit_mdec1(m, m->t_ina, 0u, SPV_DEC_OFFSET, 0u);

    m->t_inb = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_STRUCT, 3u));
    spv_push(&m->types, m->t_inb);
    spv_push(&m->types, m->t_rta_f64);
    spv_emit_dec0(m, m->t_inb, SPV_DEC_BUFFER_BLOCK);
    spv_emit_mdec0(m, m->t_inb, 0u, SPV_DEC_NON_WRITABLE);
    spv_emit_mdec1(m, m->t_inb, 0u, SPV_DEC_OFFSET, 0u);

    m->t_out = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_STRUCT, 3u));
    spv_push(&m->types, m->t_out);
    spv_push(&m->types, m->t_rta_f64);
    spv_emit_dec0(m, m->t_out, SPV_DEC_BUFFER_BLOCK);
    spv_emit_mdec0(m, m->t_out, 0u, SPV_DEC_NON_READABLE);
    spv_emit_mdec1(m, m->t_out, 0u, SPV_DEC_OFFSET, 0u);

    m->t_ptr_u_ina = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_u_ina);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_push(&m->types, m->t_ina);

    m->t_ptr_u_inb = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_u_inb);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_push(&m->types, m->t_inb);

    m->t_ptr_u_out = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_u_out);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_push(&m->types, m->t_out);

    m->t_ptr_u_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_u_f64);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_push(&m->types, m->t_f64);

    m->v_ina = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->types, m->t_ptr_u_ina);
    spv_push(&m->types, m->v_ina);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_emit_dec0(m, m->v_ina, SPV_DEC_NON_WRITABLE);
    spv_emit_dec1(m, m->v_ina, SPV_DEC_DESCRIPTOR_SET, 0u);
    spv_emit_dec1(m, m->v_ina, SPV_DEC_BINDING, 0u);

    m->v_inb = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->types, m->t_ptr_u_inb);
    spv_push(&m->types, m->v_inb);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_emit_dec0(m, m->v_inb, SPV_DEC_NON_WRITABLE);
    spv_emit_dec1(m, m->v_inb, SPV_DEC_DESCRIPTOR_SET, 0u);
    spv_emit_dec1(m, m->v_inb, SPV_DEC_BINDING, 1u);

    m->v_out = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->types, m->t_ptr_u_out);
    spv_push(&m->types, m->v_out);
    spv_push(&m->types, SPV_SC_UNIFORM);
    spv_emit_dec0(m, m->v_out, SPV_DEC_NON_READABLE);
    spv_emit_dec1(m, m->v_out, SPV_DEC_DESCRIPTOR_SET, 0u);
    spv_emit_dec1(m, m->v_out, SPV_DEC_BINDING, 2u);

    /* 24-byte PushConstant block matching gpu_vulkan.c PushElementwise:
     * { double ident @0; uint32_t n @8; uint32_t op @12; uint32_t has_b @16; uint32_t pad @20; } */
    m->t_params = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_STRUCT, 7u));
    spv_push(&m->types, m->t_params);
    spv_push(&m->types, m->t_f64);
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, m->t_u32);
    spv_push(&m->types, m->t_u32);
    spv_emit_dec0(m, m->t_params, SPV_DEC_BLOCK);
    spv_emit_mdec1(m, m->t_params, 0u, SPV_DEC_OFFSET, 0u);
    spv_emit_mdec1(m, m->t_params, 1u, SPV_DEC_OFFSET, 8u);
    spv_emit_mdec1(m, m->t_params, 2u, SPV_DEC_OFFSET, 12u);
    spv_emit_mdec1(m, m->t_params, 3u, SPV_DEC_OFFSET, 16u);
    spv_emit_mdec1(m, m->t_params, 4u, SPV_DEC_OFFSET, 20u);

    m->t_ptr_pc_params = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_pc_params);
    spv_push(&m->types, SPV_SC_PUSH_CONSTANT);
    spv_push(&m->types, m->t_params);

    m->t_ptr_pc_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_pc_f64);
    spv_push(&m->types, SPV_SC_PUSH_CONSTANT);
    spv_push(&m->types, m->t_f64);

    m->t_ptr_pc_u32 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_pc_u32);
    spv_push(&m->types, SPV_SC_PUSH_CONSTANT);
    spv_push(&m->types, m->t_u32);

    m->t_ptr_fn_f64 = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_TYPE_POINTER, 4u));
    spv_push(&m->types, m->t_ptr_fn_f64);
    spv_push(&m->types, SPV_SC_FUNCTION);
    spv_push(&m->types, m->t_f64);

    m->v_params = spv_alloc_id(m);
    spv_push(&m->types, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->types, m->t_ptr_pc_params);
    spv_push(&m->types, m->v_params);
    spv_push(&m->types, SPV_SC_PUSH_CONSTANT);

    /* Common constants */
    m->c_u32_0 = spv_const_u32(m, 0u);
    m->c_i32_0 = spv_const_i32(m, 0);
    m->c_i32_1 = spv_const_i32(m, 1);
    m->c_i32_2 = spv_const_i32(m, 2);
    m->c_i32_3 = spv_const_i32(m, 3);
    m->c_f64_0 = spv_const_f64(m, 0.0);
    m->c_f64_1 = spv_const_f64(m, 1.0);

    /* Debug names */
    spv_emit_name(m, m->id_main, "main");
    spv_emit_name(m, m->v_gid, "gl_GlobalInvocationID");
    spv_emit_name(m, m->t_ina, "InA");
    spv_emit_member_name(m, m->t_ina, 0u, "a");
    spv_emit_name(m, m->v_ina, "inA");
    spv_emit_name(m, m->t_inb, "InB");
    spv_emit_member_name(m, m->t_inb, 0u, "b");
    spv_emit_name(m, m->v_inb, "inB");
    spv_emit_name(m, m->t_out, "Out");
    spv_emit_member_name(m, m->t_out, 0u, "o");
    spv_emit_name(m, m->v_out, "outBuf");
    spv_emit_name(m, m->t_params, "Params");
    spv_emit_member_name(m, m->t_params, 0u, "ident");
    spv_emit_member_name(m, m->t_params, 1u, "n");
    spv_emit_member_name(m, m->t_params, 2u, "op");
    spv_emit_member_name(m, m->t_params, 3u, "has_b");
    spv_emit_member_name(m, m->t_params, 4u, "pad");
    spv_emit_name(m, m->v_params, "p");

    m->id_entry_label = spv_alloc_id(m);
}

static void spv_mod_free(SpvModule* m) {
    spv_buf_free(&m->caps_entry);
    spv_buf_free(&m->debug);
    spv_buf_free(&m->decs);
    spv_buf_free(&m->types);
    spv_buf_free(&m->fn_vars);
    spv_buf_free(&m->fn_body);
}

/* ============================================================================
 * Instruction Emitters (Into fn_body / fn_vars)
 * ============================================================================ */

static uint32_t spv_local_f64(SpvModule* m) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_vars, spv_op_word(SPV_OP_VARIABLE, 4u));
    spv_push(&m->fn_vars, m->t_ptr_fn_f64);
    spv_push(&m->fn_vars, id);
    spv_push(&m->fn_vars, SPV_SC_FUNCTION);
    return id;
}

static void spv_emit_label(SpvModule* m, uint32_t lbl) {
    spv_push(&m->fn_body, spv_op_word(SPV_OP_LABEL, 2u));
    spv_push(&m->fn_body, lbl);
}

static uint32_t spv_emit_load(SpvModule* m, uint32_t type_id, uint32_t ptr_id) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_LOAD, 4u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, ptr_id);
    return id;
}

static void spv_emit_store(SpvModule* m, uint32_t ptr_id, uint32_t val_id) {
    spv_push(&m->fn_body, spv_op_word(SPV_OP_STORE, 3u));
    spv_push(&m->fn_body, ptr_id);
    spv_push(&m->fn_body, val_id);
}

static uint32_t spv_emit_ac1(SpvModule* m, uint32_t ptr_type, uint32_t base, uint32_t idx0) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_ACCESS_CHAIN, 5u));
    spv_push(&m->fn_body, ptr_type);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, base);
    spv_push(&m->fn_body, idx0);
    return id;
}

static uint32_t spv_emit_ac2(SpvModule* m, uint32_t ptr_type, uint32_t base, uint32_t idx0, uint32_t idx1) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_ACCESS_CHAIN, 6u));
    spv_push(&m->fn_body, ptr_type);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, base);
    spv_push(&m->fn_body, idx0);
    spv_push(&m->fn_body, idx1);
    return id;
}

static uint32_t spv_emit_extract1(SpvModule* m, uint32_t type_id, uint32_t comp_id, uint32_t idx) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_COMPOSITE_EXTRACT, 5u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, comp_id);
    spv_push(&m->fn_body, idx);
    return id;
}

static uint32_t spv_emit_unop(SpvModule* m, uint32_t op, uint32_t type_id, uint32_t a) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(op, 4u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, a);
    return id;
}

static uint32_t spv_emit_binop(SpvModule* m, uint32_t op, uint32_t type_id, uint32_t a, uint32_t b, int no_contract) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(op, 5u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, a);
    spv_push(&m->fn_body, b);
    if (no_contract) spv_emit_dec0(m, id, SPV_DEC_NO_CONTRACTION);
    return id;
}

static uint32_t spv_emit_select(SpvModule* m, uint32_t type_id, uint32_t cond, uint32_t tval, uint32_t fval) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_SELECT, 6u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, cond);
    spv_push(&m->fn_body, tval);
    spv_push(&m->fn_body, fval);
    return id;
}

static uint32_t spv_emit_ext1(SpvModule* m, uint32_t type_id, uint32_t glsl_op, uint32_t a, int no_contract) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_EXT_INST, 6u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, m->id_glsl);
    spv_push(&m->fn_body, glsl_op);
    spv_push(&m->fn_body, a);
    if (no_contract) spv_emit_dec0(m, id, SPV_DEC_NO_CONTRACTION);
    return id;
}

static uint32_t spv_emit_ext2(SpvModule* m, uint32_t type_id, uint32_t glsl_op, uint32_t a, uint32_t b) {
    uint32_t id = spv_alloc_id(m);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_EXT_INST, 7u));
    spv_push(&m->fn_body, type_id);
    spv_push(&m->fn_body, id);
    spv_push(&m->fn_body, m->id_glsl);
    spv_push(&m->fn_body, glsl_op);
    spv_push(&m->fn_body, a);
    spv_push(&m->fn_body, b);
    return id;
}

/* ============================================================================
 * Pure Native IEEE-754 Float64 Transcendentals (ZERO f32 downcasts!)
 * Uses only SPIR-V 1.3 Shader + Float64 core ops + Float64-native GLSL.std.450
 * (FAbs, Floor, Sqrt, FMin, FMax, FrexpStruct, Ldexp).
 * ============================================================================ */

static uint32_t spv_f64_add(SpvModule* m, uint32_t a, uint32_t b) {
    return spv_emit_binop(m, SPV_OP_FADD, m->t_f64, a, b, 1);
}
static uint32_t spv_f64_sub(SpvModule* m, uint32_t a, uint32_t b) {
    return spv_emit_binop(m, SPV_OP_FSUB, m->t_f64, a, b, 1);
}
static uint32_t spv_f64_mul(SpvModule* m, uint32_t a, uint32_t b) {
    return spv_emit_binop(m, SPV_OP_FMUL, m->t_f64, a, b, 1);
}
static uint32_t spv_f64_div(SpvModule* m, uint32_t a, uint32_t b) {
    return spv_emit_binop(m, SPV_OP_FDIV, m->t_f64, a, b, 1);
}
static uint32_t spv_f64_neg(SpvModule* m, uint32_t a) {
    return spv_emit_unop(m, SPV_OP_FNEGATE, m->t_f64, a);
}
static uint32_t spv_f64_horner(SpvModule* m, uint32_t z, const double* coeffs, size_t n) {
    uint32_t acc = spv_const_f64(m, coeffs[n - 1u]);
    for (size_t i = n - 1u; i > 0u; --i) {
        acc = spv_f64_add(m, spv_f64_mul(m, acc, z), spv_const_f64(m, coeffs[i - 1u]));
    }
    return acc;
}

static uint32_t spv_f64_pos_inf(SpvModule* m) {
    uint32_t big = spv_const_f64(m, 1.0e308);
    return spv_f64_mul(m, big, big);
}

static uint32_t spv_f64_qnan(SpvModule* m) {
    return spv_f64_div(m, m->c_f64_0, m->c_f64_0);
}

/* Safe x * 2^k in f64 for k in [-2044, +2044] by splitting k = k1 + k2
 * so both Ldexp exponents remain strictly within [-1022, +1024]. */
static uint32_t spv_emit_f64_scale_pow2(SpvModule* m, uint32_t x, uint32_t k_i32) {
    uint32_t k1 = spv_emit_binop(m, SPV_OP_SHIFT_RIGHT_ARITH, m->t_i32, k_i32, m->c_i32_1, 0);
    uint32_t k2 = spv_emit_binop(m, SPV_OP_ISUB, m->t_i32, k_i32, k1, 0);
    uint32_t t1 = spv_emit_ext2(m, m->t_f64, GLSL_STD_450_LDEXP, x, k1);
    return spv_emit_ext2(m, m->t_f64, GLSL_STD_450_LDEXP, t1, k2);
}

/* Pure native Float64 exp(x): full [-745, +709.78] range, 53-bit precision! */
static uint32_t spv_emit_f64_exp(SpvModule* m, uint32_t x) {
    static const double kExpCoeffs[14] = {
        1.0,
        1.0,
        0.5,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0
    };
    uint32_t hi_lim = spv_const_f64(m, 709.78271289338397);
    uint32_t lo_lim = spv_const_f64(m, -745.13321910194122);
    uint32_t xc = spv_emit_ext2(m, m->t_f64, GLSL_STD_450_FMAX, lo_lim,
                                spv_emit_ext2(m, m->t_f64, GLSL_STD_450_FMIN, hi_lim, x));
    uint32_t inv_ln2 = spv_const_f64(m, 1.44269504088896340736);
    uint32_t half = spv_const_f64(m, 0.5);
    /* Exact 32-bit hi + 53-bit lo split of ln(2): k_f * ln2_hi is exact in f64! */
    uint32_t ln2_hi = spv_const_f64(m, 0.69314718036912382);
    uint32_t ln2_lo = spv_const_f64(m, 1.9082149292705877e-10);

    uint32_t k_f = spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FLOOR,
                                 spv_f64_add(m, spv_f64_mul(m, xc, inv_ln2), half), 0);
    uint32_t k_i = spv_emit_unop(m, SPV_OP_CONVERT_FTOS, m->t_i32, k_f);
    uint32_t r = spv_f64_sub(m, spv_f64_sub(m, xc, spv_f64_mul(m, k_f, ln2_hi)),
                             spv_f64_mul(m, k_f, ln2_lo));
    uint32_t poly = spv_f64_horner(m, r, kExpCoeffs, 14u);
    uint32_t scaled = spv_emit_f64_scale_pow2(m, poly, k_i);

    uint32_t is_ovf = spv_emit_binop(m, SPV_OP_FORD_GTE, m->t_bool, x, hi_lim, 0);
    uint32_t is_udf = spv_emit_binop(m, SPV_OP_FORD_LTE, m->t_bool, x, lo_lim, 0);
    uint32_t is_not_nan = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, x, x, 0);
    uint32_t r1 = spv_emit_select(m, m->t_f64, is_udf, m->c_f64_0, scaled);
    uint32_t r2 = spv_emit_select(m, m->t_f64, is_ovf, spv_f64_pos_inf(m), r1);
    return spv_emit_select(m, m->t_f64, is_not_nan, r2, x);
}

/* Pure native Float64 log(x): FrexpStruct + [sqrt(2)/2, sqrt(2)] odd series! */
static uint32_t spv_emit_f64_log(SpvModule* m, uint32_t x) {
    static const double kLogOddCoeffs[10] = {
        2.0 / 3.0,
        2.0 / 5.0,
        2.0 / 7.0,
        2.0 / 9.0,
        2.0 / 11.0,
        2.0 / 13.0,
        2.0 / 15.0,
        2.0 / 17.0,
        2.0 / 19.0,
        2.0 / 21.0
    };
    uint32_t is_pos = spv_emit_binop(m, SPV_OP_FORD_GT, m->t_bool, x, m->c_f64_0, 0);
    uint32_t max_fin = spv_const_f64(m, 1.7976931348623157e308);
    uint32_t is_pinf = spv_emit_binop(m, SPV_OP_FORD_GT, m->t_bool, x, max_fin, 0);
    uint32_t is_zero = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, x, m->c_f64_0, 0);
    uint32_t is_fin_pos = spv_emit_binop(m, SPV_OP_LOGICAL_AND, m->t_bool, is_pos,
                                         spv_emit_unop(m, SPV_OP_LOGICAL_NOT, m->t_bool, is_pinf), 0);
    uint32_t xs = spv_emit_select(m, m->t_f64, is_fin_pos, x, m->c_f64_1);

    uint32_t fr = spv_emit_ext1(m, m->t_frexp_f64, GLSL_STD_450_FREXP_STRUCT, xs, 0);
    uint32_t sig = spv_emit_extract1(m, m->t_f64, fr, 0u);
    uint32_t exp_i = spv_emit_extract1(m, m->t_i32, fr, 1u);

    uint32_t sqrt1_2 = spv_const_f64(m, 0.70710678118654752440);
    uint32_t c_two = spv_const_f64(m, 2.0);
    uint32_t lt_s2 = spv_emit_binop(m, SPV_OP_FORD_LT, m->t_bool, sig, sqrt1_2, 0);
    uint32_t f = spv_emit_select(m, m->t_f64, lt_s2, spv_f64_mul(m, sig, c_two), sig);
    uint32_t n_i = spv_emit_select(m, m->t_i32, lt_s2,
                                   spv_emit_binop(m, SPV_OP_ISUB, m->t_i32, exp_i, m->c_i32_1, 0),
                                   exp_i);

    uint32_t s = spv_f64_div(m, spv_f64_sub(m, f, m->c_f64_1), spv_f64_add(m, f, m->c_f64_1));
    uint32_t s2 = spv_f64_mul(m, s, s);
    uint32_t p = spv_f64_horner(m, s2, kLogOddCoeffs, 10u);
    uint32_t log_f = spv_f64_add(m, spv_f64_mul(m, c_two, s),
                                 spv_f64_mul(m, s, spv_f64_mul(m, s2, p)));

    uint32_t n_f = spv_emit_unop(m, SPV_OP_CONVERT_STOF, m->t_f64, n_i);
    uint32_t ln2_hi = spv_const_f64(m, 0.69314718036912382);
    uint32_t ln2_lo = spv_const_f64(m, 1.9082149292705877e-10);
    uint32_t core = spv_f64_add(m, spv_f64_mul(m, n_f, ln2_hi),
                                spv_f64_add(m, spv_f64_mul(m, n_f, ln2_lo), log_f));

    uint32_t pinf = spv_f64_pos_inf(m);
    uint32_t ninf = spv_f64_neg(m, pinf);
    uint32_t r1 = spv_emit_select(m, m->t_f64, is_zero, ninf, spv_f64_qnan(m));
    uint32_t r2 = spv_emit_select(m, m->t_f64, is_pinf, pinf, r1);
    return spv_emit_select(m, m->t_f64, is_fin_pos, core, r2);
}

/* Pure native Float64 sin(x) / cos(x): 3-term Cody-Waite + degree-17/16 Horner! */
static uint32_t spv_emit_f64_trig(SpvModule* m, uint32_t x, int is_cos) {
    static const double kSinCoeffs[8] = {
        -1.0 / 6.0,
         1.0 / 120.0,
        -1.0 / 5040.0,
         1.0 / 362880.0,
        -1.0 / 39916800.0,
         1.0 / 6227020800.0,
        -1.0 / 1307674368000.0,
         1.0 / 355687428096000.0
    };
    static const double kCosCoeffs[8] = {
        -1.0 / 2.0,
         1.0 / 24.0,
        -1.0 / 720.0,
         1.0 / 40320.0,
        -1.0 / 3628800.0,
         1.0 / 479001600.0,
        -1.0 / 87178291200.0,
         1.0 / 20922789888000.0
    };
    uint32_t max_fin = spv_const_f64(m, 1.7976931348623157e308);
    uint32_t ax = spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FABS, x, 0);
    uint32_t is_fin = spv_emit_binop(m, SPV_OP_FORD_LTE, m->t_bool, ax, max_fin, 0);
    uint32_t xf = spv_emit_select(m, m->t_f64, is_fin, x, m->c_f64_0);

    uint32_t two_over_pi = spv_const_f64(m, 0.63661977236758134308);
    uint32_t half = spv_const_f64(m, 0.5);
    uint32_t pio2_1 = spv_const_f64(m, 1.5707963109016418);
    uint32_t pio2_2 = spv_const_f64(m, 1.5893254712295857e-08);
    uint32_t pio2_3 = spv_const_f64(m, 6.123233995736766e-17);

    uint32_t k_f = spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FLOOR,
                                 spv_f64_add(m, spv_f64_mul(m, xf, two_over_pi), half), 0);
    uint32_t r = spv_f64_sub(m, spv_f64_sub(m, spv_f64_sub(m, xf, spv_f64_mul(m, k_f, pio2_1)),
                                            spv_f64_mul(m, k_f, pio2_2)),
                             spv_f64_mul(m, k_f, pio2_3));

    /* Exact quadrant q in {0,1,2,3} without i32 overflow on large k_f */
    uint32_t c_qtr = spv_const_f64(m, 0.25);
    uint32_t c_four = spv_const_f64(m, 4.0);
    uint32_t k_q4 = spv_f64_sub(m, k_f,
                                spv_f64_mul(m, c_four,
                                            spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FLOOR,
                                                          spv_f64_mul(m, k_f, c_qtr), 0)));
    uint32_t q = spv_emit_unop(m, SPV_OP_CONVERT_FTOS, m->t_i32, k_q4);

    uint32_t r2 = spv_f64_mul(m, r, r);
    uint32_t sin_p = spv_f64_add(m, r, spv_f64_mul(m, r, spv_f64_mul(m, r2, spv_f64_horner(m, r2, kSinCoeffs, 8u))));
    uint32_t cos_p = spv_f64_add(m, m->c_f64_1, spv_f64_mul(m, r2, spv_f64_horner(m, r2, kCosCoeffs, 8u)));
    uint32_t nsin_p = spv_f64_neg(m, sin_p);
    uint32_t ncos_p = spv_f64_neg(m, cos_p);

    uint32_t is_q0 = spv_emit_binop(m, SPV_OP_IEQUAL, m->t_bool, q, m->c_i32_0, 0);
    uint32_t is_q1 = spv_emit_binop(m, SPV_OP_IEQUAL, m->t_bool, q, m->c_i32_1, 0);
    uint32_t is_q2 = spv_emit_binop(m, SPV_OP_IEQUAL, m->t_bool, q, m->c_i32_2, 0);

    uint32_t v0 = is_cos ? cos_p  : sin_p;
    uint32_t v1 = is_cos ? nsin_p : cos_p;
    uint32_t v2 = is_cos ? ncos_p : nsin_p;
    uint32_t v3 = is_cos ? sin_p  : ncos_p;

    uint32_t sel = spv_emit_select(m, m->t_f64, is_q2, v2, v3);
    sel = spv_emit_select(m, m->t_f64, is_q1, v1, sel);
    sel = spv_emit_select(m, m->t_f64, is_q0, v0, sel);
    return spv_emit_select(m, m->t_f64, is_fin, sel, spv_f64_qnan(m));
}

/* Pure native Float64 tanh(x): cancellation-free small-|x| expm1 + saturation! */
static uint32_t spv_emit_f64_tanh(SpvModule* m, uint32_t x) {
    static const double kExpm1Coeffs[15] = {
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40320.0,
        1.0 / 362880.0,
        1.0 / 3628800.0,
        1.0 / 39916800.0,
        1.0 / 479001600.0,
        1.0 / 6227020800.0,
        1.0 / 87178291200.0,
        1.0 / 1307674368000.0
    };
    uint32_t ax = spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FABS, x, 0);
    uint32_t is_neg = spv_emit_binop(m, SPV_OP_FORD_LT, m->t_bool, x, m->c_f64_0, 0);
    uint32_t is_not_nan = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, x, x, 0);
    uint32_t c_two = spv_const_f64(m, 2.0);
    uint32_t c_small = spv_const_f64(m, 0.25);
    uint32_t c_sat = spv_const_f64(m, 20.0);

    uint32_t ax_small = spv_emit_ext2(m, m->t_f64, GLSL_STD_450_FMIN, ax, c_small);
    uint32_t u = spv_f64_mul(m, c_two, ax_small);
    uint32_t t = spv_f64_mul(m, u, spv_f64_horner(m, u, kExpm1Coeffs, 15u));
    uint32_t mag_small = spv_f64_div(m, t, spv_f64_add(m, t, c_two));

    uint32_t e = spv_emit_f64_exp(m, spv_f64_neg(m, spv_f64_mul(m, c_two, ax)));
    uint32_t mag_med = spv_f64_div(m, spv_f64_sub(m, m->c_f64_1, e), spv_f64_add(m, m->c_f64_1, e));

    uint32_t is_small = spv_emit_binop(m, SPV_OP_FORD_LT, m->t_bool, ax, c_small, 0);
    uint32_t is_large = spv_emit_binop(m, SPV_OP_FORD_GTE, m->t_bool, ax, c_sat, 0);
    uint32_t mag = spv_emit_select(m, m->t_f64, is_small, mag_small, mag_med);
    mag = spv_emit_select(m, m->t_f64, is_large, m->c_f64_1, mag);
    uint32_t signed_res = spv_emit_select(m, m->t_f64, is_neg, spv_f64_neg(m, mag), mag);
    return spv_emit_select(m, m->t_f64, is_not_nan, signed_res, x);
}

/* Pure native Float64 sigmoid(x): overflow-free across full f64 range including -90, -700! */
static uint32_t spv_emit_f64_sigmoid(SpvModule* m, uint32_t x) {
    uint32_t ax = spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FABS, x, 0);
    uint32_t e = spv_emit_f64_exp(m, spv_f64_neg(m, ax));
    uint32_t den = spv_f64_add(m, m->c_f64_1, e);
    uint32_t is_neg = spv_emit_binop(m, SPV_OP_FORD_LT, m->t_bool, x, m->c_f64_0, 0);
    uint32_t num = spv_emit_select(m, m->t_f64, is_neg, e, m->c_f64_1);
    uint32_t res = spv_f64_div(m, num, den);
    uint32_t is_not_nan = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, x, x, 0);
    return spv_emit_select(m, m->t_f64, is_not_nan, res, x);
}

/* Pure native Float64 pow(a, b) = exp(b * log(a)) with edge-case guards! */
static uint32_t spv_emit_f64_pow(SpvModule* m, uint32_t a, uint32_t b) {
    uint32_t core = spv_emit_f64_exp(m, spv_f64_mul(m, b, spv_emit_f64_log(m, a)));
    uint32_t b_is_0 = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, b, m->c_f64_0, 0);
    uint32_t a_is_1 = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, a, m->c_f64_1, 0);
    uint32_t a_is_0 = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, a, m->c_f64_0, 0);
    uint32_t b_gt_0 = spv_emit_binop(m, SPV_OP_FORD_GT, m->t_bool, b, m->c_f64_0, 0);
    uint32_t a_ok = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, a, a, 0);
    uint32_t b_ok = spv_emit_binop(m, SPV_OP_FORD_EQ, m->t_bool, b, b, 0);
    uint32_t both_ok = spv_emit_binop(m, SPV_OP_LOGICAL_AND, m->t_bool, a_ok, b_ok, 0);
    uint32_t r = spv_emit_select(m, m->t_f64, a_is_0,
                                 spv_emit_select(m, m->t_f64, b_gt_0, m->c_f64_0, spv_f64_pos_inf(m)),
                                 core);
    r = spv_emit_select(m, m->t_f64, a_is_1, m->c_f64_1, r);
    r = spv_emit_select(m, m->t_f64, b_is_0, m->c_f64_1, r);
    return spv_emit_select(m, m->t_f64, both_ok, r, spv_f64_qnan(m));
}

/* Shared compute shader prologue:
 *   idx = gl_GlobalInvocationID.x;
 *   if (idx >= p.n) return;
 *   val_x = InA.a[idx];
 *   val_ident = p.ident;
 *   val_y = (p.has_b != 0u) ? InB.b[idx] : val_ident;
 */
static void spv_emit_prologue(SpvModule* m) {
    uint32_t y_var = spv_local_f64(m);

    uint32_t gid_val = spv_emit_load(m, m->t_v3u32, m->v_gid);
    m->val_idx = spv_emit_extract1(m, m->t_u32, gid_val, 0u);

    uint32_t n_ptr = spv_emit_ac1(m, m->t_ptr_pc_u32, m->v_params, m->c_i32_1);
    uint32_t n_val = spv_emit_load(m, m->t_u32, n_ptr);
    uint32_t oob = spv_emit_binop(m, SPV_OP_UGTE, m->t_bool, m->val_idx, n_val, 0);

    uint32_t lbl_ret = spv_alloc_id(m);
    uint32_t lbl_body = spv_alloc_id(m);
    m->lbl_outer_merge = spv_alloc_id(m);

    spv_push(&m->fn_body, spv_op_word(SPV_OP_SELECTION_MERGE, 3u));
    spv_push(&m->fn_body, m->lbl_outer_merge);
    spv_push(&m->fn_body, 0u);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_BRANCH_CONDITIONAL, 4u));
    spv_push(&m->fn_body, oob);
    spv_push(&m->fn_body, lbl_ret);
    spv_push(&m->fn_body, lbl_body);

    spv_emit_label(m, lbl_ret);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_RETURN, 1u));

    spv_emit_label(m, lbl_body);
    uint32_t a_ptr = spv_emit_ac2(m, m->t_ptr_u_f64, m->v_ina, m->c_i32_0, m->val_idx);
    m->val_x = spv_emit_load(m, m->t_f64, a_ptr);

    uint32_t ident_ptr = spv_emit_ac1(m, m->t_ptr_pc_f64, m->v_params, m->c_i32_0);
    m->val_ident = spv_emit_load(m, m->t_f64, ident_ptr);

    uint32_t hasb_ptr = spv_emit_ac1(m, m->t_ptr_pc_u32, m->v_params, m->c_i32_3);
    uint32_t hasb_val = spv_emit_load(m, m->t_u32, hasb_ptr);
    uint32_t hasb_nz = spv_emit_binop(m, SPV_OP_INOT_EQUAL, m->t_bool, hasb_val, m->c_u32_0, 0);

    uint32_t lbl_load_b = spv_alloc_id(m);
    uint32_t lbl_use_id = spv_alloc_id(m);
    uint32_t lbl_y_merge = spv_alloc_id(m);

    spv_push(&m->fn_body, spv_op_word(SPV_OP_SELECTION_MERGE, 3u));
    spv_push(&m->fn_body, lbl_y_merge);
    spv_push(&m->fn_body, 0u);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_BRANCH_CONDITIONAL, 4u));
    spv_push(&m->fn_body, hasb_nz);
    spv_push(&m->fn_body, lbl_load_b);
    spv_push(&m->fn_body, lbl_use_id);

    spv_emit_label(m, lbl_load_b);
    uint32_t b_ptr = spv_emit_ac2(m, m->t_ptr_u_f64, m->v_inb, m->c_i32_0, m->val_idx);
    uint32_t b_val = spv_emit_load(m, m->t_f64, b_ptr);
    spv_emit_store(m, y_var, b_val);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_BRANCH, 2u));
    spv_push(&m->fn_body, lbl_y_merge);

    spv_emit_label(m, lbl_use_id);
    spv_emit_store(m, y_var, m->val_ident);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_BRANCH, 2u));
    spv_push(&m->fn_body, lbl_y_merge);

    spv_emit_label(m, lbl_y_merge);
    m->val_y = spv_emit_load(m, m->t_f64, y_var);
}

static void spv_emit_epilogue(SpvModule* m, uint32_t res_id) {
    uint32_t o_ptr = spv_emit_ac2(m, m->t_ptr_u_f64, m->v_out, m->c_i32_0, m->val_idx);
    spv_emit_store(m, o_ptr, res_id);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_BRANCH, 2u));
    spv_push(&m->fn_body, m->lbl_outer_merge);

    spv_emit_label(m, m->lbl_outer_merge);
    spv_push(&m->fn_body, spv_op_word(SPV_OP_RETURN, 1u));
    spv_push(&m->fn_body, spv_op_word(SPV_OP_FUNCTION_END, 1u));
}

static EshkolWgslStatus spv_finalize(SpvModule* m, uint32_t** out_words, size_t* out_word_count) {
    if (m->err != EWGSL_OK) return m->err;
    if (m->caps_entry.oom || m->debug.oom || m->decs.oom ||
        m->types.oom || m->fn_vars.oom || m->fn_body.oom) {
        return EWGSL_ERR_ALLOC;
    }

    SpvBuf out;
    spv_buf_init(&out);
    size_t total = 5u + m->caps_entry.len + m->debug.len + m->decs.len +
                   m->types.len + 5u + 2u + m->fn_vars.len + m->fn_body.len;
    if (!spv_buf_reserve(&out, total)) {
        spv_buf_free(&out);
        return EWGSL_ERR_ALLOC;
    }

    /* SPIR-V 1.3 Header (5 words) */
    spv_push(&out, SPV_MAGIC);
    spv_push(&out, SPV_VERSION_1_3);
    spv_push(&out, SPV_GENERATOR_ESHKOL);
    spv_push(&out, m->next_id);
    spv_push(&out, 0u);

    /* Sections in canonical SPIR-V 1.3 logical order */
    spv_push_words(&out, m->caps_entry.data, m->caps_entry.len);
    spv_push_words(&out, m->debug.data, m->debug.len);
    spv_push_words(&out, m->decs.data, m->decs.len);
    spv_push_words(&out, m->types.data, m->types.len);

    /* OpFunction %void %main None %fn_void */
    spv_push(&out, spv_op_word(SPV_OP_FUNCTION, 5u));
    spv_push(&out, m->t_void);
    spv_push(&out, m->id_main);
    spv_push(&out, 0u);
    spv_push(&out, m->t_fn_void);

    /* Entry OpLabel + function-scope OpVariables + function body */
    spv_push(&out, spv_op_word(SPV_OP_LABEL, 2u));
    spv_push(&out, m->id_entry_label);
    spv_push_words(&out, m->fn_vars.data, m->fn_vars.len);
    spv_push_words(&out, m->fn_body.data, m->fn_body.len);

    if (out.oom) {
        spv_buf_free(&out);
        return EWGSL_ERR_ALLOC;
    }

    *out_words = out.data;
    *out_word_count = out.len;
    return EWGSL_OK;
}

/* ============================================================================
 * AST Lowering (EshkolSymExpr -> Pure Native Float64 SPIR-V 1.3 SSA)
 * ============================================================================ */

static uint32_t spv_slot_value(const SpvModule* m, size_t slot) {
    if (slot == 0u) return m->val_x;
    if (slot == 1u) return m->val_y;
    return m->val_ident;
}

static uint32_t spv_resolve_var(SpvModule* m, const char* name) {
    if (!name || !name[0]) {
        m->err = EWGSL_ERR_INVALID_ARG;
        return 0u;
    }
    /* Strictly positional declared parameter lookup when var_names were supplied! */
    for (size_t i = 0; i < m->var_slot_count; ++i) {
        if (strcmp(m->var_slots[i], name) == 0) {
            return spv_slot_value(m, i);
        }
    }
    if (m->strict_declared_vars) {
        m->err = EWGSL_ERR_INVALID_ARG;
        return 0u;
    }
    /* Fallback discovery-order binding only when caller passed var_names=NULL, var_count=0 */
    if (m->var_slot_count >= 3u) {
        m->err = EWGSL_ERR_INVALID_ARG;
        return 0u;
    }
    size_t slot = m->var_slot_count++;
    m->var_slots[slot] = name;
    return spv_slot_value(m, slot);
}

static uint32_t spv_lower_expr(SpvModule* m, const EshkolSymExpr* n, int depth) {
    if (m->err != EWGSL_OK) return 0u;
    if (!n) {
        m->err = EWGSL_ERR_NULL;
        return 0u;
    }
    if (depth > SPV_MAX_AST_DEPTH) {
        m->err = EWGSL_ERR_INVALID_ARG;
        return 0u;
    }

    switch (n->op) {
    case ESYM_CONST:
        return spv_const_f64(m, n->const_val);

    case ESYM_VAR:
    case ESYM_PARAM:
        return spv_resolve_var(m, n->name);

    case ESYM_NEG: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_f64_neg(m, a);
    }

    case ESYM_ABS: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_ext1(m, m->t_f64, GLSL_STD_450_FABS, a, 0);
    }

    case ESYM_SQRT: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_ext1(m, m->t_f64, GLSL_STD_450_SQRT, a, 1);
    }

    case ESYM_EXP: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_f64_exp(m, a);
    }

    case ESYM_LOG: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_f64_log(m, a);
    }

    case ESYM_SIN: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_f64_trig(m, a, 0);
    }

    case ESYM_COS: {
        uint32_t a = spv_lower_expr(m, n->left, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_f64_trig(m, a, 1);
    }

    case ESYM_ADD:
    case ESYM_SUB:
    case ESYM_MUL:
    case ESYM_DIV: {
        uint32_t l = spv_lower_expr(m, n->left, depth + 1);
        uint32_t r = spv_lower_expr(m, n->right, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        uint32_t op = SPV_OP_FADD;
        if (n->op == ESYM_SUB) op = SPV_OP_FSUB;
        else if (n->op == ESYM_MUL) op = SPV_OP_FMUL;
        else if (n->op == ESYM_DIV) op = SPV_OP_FDIV;
        return spv_emit_binop(m, op, m->t_f64, l, r, 1);
    }

    case ESYM_POW: {
        uint32_t l = spv_lower_expr(m, n->left, depth + 1);
        uint32_t r = spv_lower_expr(m, n->right, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_f64_pow(m, l, r);
    }

    case ESYM_MIN: {
        uint32_t l = spv_lower_expr(m, n->left, depth + 1);
        uint32_t r = spv_lower_expr(m, n->right, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_ext2(m, m->t_f64, GLSL_STD_450_FMIN, l, r);
    }

    case ESYM_MAX: {
        uint32_t l = spv_lower_expr(m, n->left, depth + 1);
        uint32_t r = spv_lower_expr(m, n->right, depth + 1);
        if (m->err != EWGSL_OK) return 0u;
        return spv_emit_ext2(m, m->t_f64, GLSL_STD_450_FMAX, l, r);
    }

    case ESYM_CLOSURE:
    case ESYM_HEAP_ALLOC:
    case ESYM_RECURSE:
        m->err = EWGSL_ERR_FORBIDDEN_GPU_OP;
        return 0u;

    default:
        m->err = EWGSL_ERR_INVALID_ARG;
        return 0u;
    }
}

/* ============================================================================
 * Public Entrypoints
 * ============================================================================ */

EshkolWgslStatus eshkol_spirv_emit_law_kernel_f64(
    const EshkolSymExpr* expr,
    const char* const* var_names,
    size_t var_count,
    uint32_t** out_words,
    size_t* out_word_count
) {
    if (!expr || !out_words || !out_word_count) return EWGSL_ERR_NULL;
    if (var_count > 3u || (var_count > 0u && !var_names)) return EWGSL_ERR_INVALID_ARG;
    for (size_t i = 0; i < var_count; ++i) {
        if (!var_names[i] || !var_names[i][0]) return EWGSL_ERR_INVALID_ARG;
    }
    *out_words = NULL;
    *out_word_count = 0u;

    SpvModule m;
    spv_mod_init(&m);
    if (var_count > 0u) {
        for (size_t i = 0; i < var_count; ++i) {
            m.var_slots[i] = var_names[i];
        }
        m.var_slot_count = var_count;
        m.strict_declared_vars = 1;
    }
    spv_emit_prologue(&m);

    uint32_t res = spv_lower_expr(&m, expr, 0);
    if (m.err == EWGSL_OK) {
        spv_emit_epilogue(&m, res);
    }

    EshkolWgslStatus st = spv_finalize(&m, out_words, out_word_count);
    spv_mod_free(&m);
    return st;
}

EshkolWgslStatus eshkol_spirv_emit_elementwise_f64(
    uint32_t** out_words,
    size_t* out_word_count
) {
    if (!out_words || !out_word_count) return EWGSL_ERR_NULL;
    *out_words = NULL;
    *out_word_count = 0u;

    SpvModule m;
    spv_mod_init(&m);
    uint32_t r_var = spv_local_f64(&m);
    spv_emit_prologue(&m);

    uint32_t op_ptr = spv_emit_ac1(&m, m.t_ptr_pc_u32, m.v_params, m.c_i32_2);
    uint32_t op_val = spv_emit_load(&m, m.t_u32, op_ptr);

    /* Switch over all 15 EshkolElementwiseOp opcodes (0..14) in pure Float64 */
    uint32_t lbl_sw_merge = spv_alloc_id(&m);
    uint32_t lbl_def = spv_alloc_id(&m);
    uint32_t lbl_case[15];
    for (uint32_t i = 0; i < 15u; ++i) {
        lbl_case[i] = spv_alloc_id(&m);
    }

    spv_push(&m.fn_body, spv_op_word(SPV_OP_SELECTION_MERGE, 3u));
    spv_push(&m.fn_body, lbl_sw_merge);
    spv_push(&m.fn_body, 0u);
    spv_push(&m.fn_body, spv_op_word(SPV_OP_SWITCH, 3u + 15u * 2u));
    spv_push(&m.fn_body, op_val);
    spv_push(&m.fn_body, lbl_def);
    for (uint32_t i = 0; i < 15u; ++i) {
        spv_push(&m.fn_body, i);
        spv_push(&m.fn_body, lbl_case[i]);
    }

    for (uint32_t op = 0u; op < 15u; ++op) {
        spv_emit_label(&m, lbl_case[op]);
        uint32_t v = m.val_x;
        switch (op) {
        case 0u:  /* ADD */
            v = spv_f64_add(&m, m.val_x, m.val_y);
            break;
        case 1u:  /* SUB */
            v = spv_f64_sub(&m, m.val_x, m.val_y);
            break;
        case 2u:  /* MUL */
            v = spv_f64_mul(&m, m.val_x, m.val_y);
            break;
        case 3u:  /* DIV */
            v = spv_f64_div(&m, m.val_x, m.val_y);
            break;
        case 4u:  /* NEG */
            v = spv_f64_neg(&m, m.val_x);
            break;
        case 5u:  /* ABS */
            v = spv_emit_ext1(&m, m.t_f64, GLSL_STD_450_FABS, m.val_x, 0);
            break;
        case 6u:  /* EXP (pure f64) */
            v = spv_emit_f64_exp(&m, m.val_x);
            break;
        case 7u:  /* LOG (pure f64) */
            v = spv_emit_f64_log(&m, m.val_x);
            break;
        case 8u:  /* SIN (pure f64) */
            v = spv_emit_f64_trig(&m, m.val_x, 0);
            break;
        case 9u:  /* COS (pure f64) */
            v = spv_emit_f64_trig(&m, m.val_x, 1);
            break;
        case 10u: /* TANH (pure f64) */
            v = spv_emit_f64_tanh(&m, m.val_x);
            break;
        case 11u: { /* RELU: (x > 0.0) ? x : 0.0 */
            uint32_t gt = spv_emit_binop(&m, SPV_OP_FORD_GT, m.t_bool, m.val_x, m.c_f64_0, 0);
            v = spv_emit_select(&m, m.t_f64, gt, m.val_x, m.c_f64_0);
            break;
        }
        case 12u: /* SIGMOID (pure f64, overflow-free) */
            v = spv_emit_f64_sigmoid(&m, m.val_x);
            break;
        case 13u: /* SQRT */
            v = spv_emit_ext1(&m, m.t_f64, GLSL_STD_450_SQRT, m.val_x, 1);
            break;
        case 14u: /* RECIPROCAL */
            v = spv_f64_div(&m, m.c_f64_1, m.val_x);
            break;
        default:
            break;
        }
        spv_emit_store(&m, r_var, v);
        spv_push(&m.fn_body, spv_op_word(SPV_OP_BRANCH, 2u));
        spv_push(&m.fn_body, lbl_sw_merge);
    }

    spv_emit_label(&m, lbl_def);
    spv_emit_store(&m, r_var, m.val_x);
    spv_push(&m.fn_body, spv_op_word(SPV_OP_BRANCH, 2u));
    spv_push(&m.fn_body, lbl_sw_merge);

    spv_emit_label(&m, lbl_sw_merge);
    uint32_t res = spv_emit_load(&m, m.t_f64, r_var);
    spv_emit_epilogue(&m, res);

    EshkolWgslStatus st = spv_finalize(&m, out_words, out_word_count);
    spv_mod_free(&m);
    return st;
}

void eshkol_spirv_free(uint32_t* words) {
    free(words);
}

/* ============================================================================
 * Hardened Structural, CFG & Dominance SPIR-V 1.3 Binary Validator
 * ============================================================================ */

static void spv_set_err(char* err_buf, size_t err_cap, const char* msg) {
    if (err_buf && err_cap > 0u) {
        snprintf(err_buf, err_cap, "%s", msg);
    }
}

/* Verify a SPIR-V NUL-terminated literal string starting at words[pos + start_w],
 * checking that a NUL byte exists before wc, all trailing padding bytes in the
 * terminating word are 0, and (if expected != NULL) matching expected verbatim. */
static int spv_check_literal_str(
    const uint32_t* words,
    size_t pos,
    uint32_t wc,
    uint32_t start_w,
    const char* expected,
    uint32_t* out_next_w
) {
    if (start_w >= wc) return 0;
    char buf[256];
    size_t blen = 0u;
    int found_nul = 0;
    uint32_t widx = start_w;
    for (; widx < wc; ++widx) {
        uint32_t w = words[pos + (size_t)widx];
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint8_t ch = (uint8_t)((w >> (b * 8u)) & 0xFFu);
            if (!found_nul) {
                if (ch == 0u) {
                    found_nul = 1;
                } else if (blen + 1u < sizeof(buf)) {
                    buf[blen++] = (char)ch;
                } else {
                    return 0;
                }
            } else {
                /* SPIR-V spec requires all bytes after NUL in final word to be 0 */
                if (ch != 0u) return 0;
            }
        }
        if (found_nul) {
            widx++;
            break;
        }
    }
    if (!found_nul) return 0;
    buf[blen] = '\0';
    if (expected && strcmp(buf, expected) != 0) return 0;
    if (out_next_w) *out_next_w = widx;
    return 1;
}

static int spv_op_result_pos(uint32_t op) {
    switch (op) {
    case SPV_OP_EXT_INST_IMPORT:
    case SPV_OP_TYPE_VOID:
    case SPV_OP_TYPE_BOOL:
    case SPV_OP_TYPE_INT:
    case SPV_OP_TYPE_FLOAT:
    case SPV_OP_TYPE_VECTOR:
    case SPV_OP_TYPE_RUNTIME_ARRAY:
    case SPV_OP_TYPE_STRUCT:
    case SPV_OP_TYPE_POINTER:
    case SPV_OP_TYPE_FUNCTION:
    case SPV_OP_LABEL:
        return 1;
    case SPV_OP_EXT_INST:
    case SPV_OP_CONSTANT:
    case SPV_OP_FUNCTION:
    case SPV_OP_VARIABLE:
    case SPV_OP_LOAD:
    case SPV_OP_ACCESS_CHAIN:
    case SPV_OP_COMPOSITE_CONSTRUCT:
    case SPV_OP_COMPOSITE_EXTRACT:
    case SPV_OP_CONVERT_FTOS:
    case SPV_OP_CONVERT_STOF:
    case SPV_OP_FCONVERT:
    case SPV_OP_BITCAST:
    case SPV_OP_FNEGATE:
    case SPV_OP_IADD:
    case SPV_OP_FADD:
    case SPV_OP_ISUB:
    case SPV_OP_FSUB:
    case SPV_OP_IMUL:
    case SPV_OP_FMUL:
    case SPV_OP_FDIV:
    case SPV_OP_LOGICAL_OR:
    case SPV_OP_LOGICAL_AND:
    case SPV_OP_LOGICAL_NOT:
    case SPV_OP_SELECT:
    case SPV_OP_IEQUAL:
    case SPV_OP_INOT_EQUAL:
    case SPV_OP_SGT:
    case SPV_OP_UGTE:
    case SPV_OP_SGTE:
    case SPV_OP_SLT:
    case SPV_OP_FORD_EQ:
    case SPV_OP_FORD_LT:
    case SPV_OP_FORD_GT:
    case SPV_OP_FORD_LTE:
    case SPV_OP_FORD_GTE:
    case SPV_OP_SHIFT_RIGHT_LOG:
    case SPV_OP_SHIFT_RIGHT_ARITH:
    case SPV_OP_SHIFT_LEFT_LOG:
    case SPV_OP_BITWISE_OR:
    case SPV_OP_BITWISE_AND:
    case SPV_OP_PHI:
        return 2;
    default:
        return 0;
    }
}

static int spv_is_terminator(uint32_t op) {
    return op == SPV_OP_BRANCH || op == SPV_OP_BRANCH_CONDITIONAL ||
           op == SPV_OP_SWITCH || op == SPV_OP_RETURN;
}

static int spv_is_fn_body_op(uint32_t op) {
    switch (op) {
    case SPV_OP_LABEL:
    case SPV_OP_VARIABLE:
    case SPV_OP_LOAD:
    case SPV_OP_STORE:
    case SPV_OP_ACCESS_CHAIN:
    case SPV_OP_COMPOSITE_CONSTRUCT:
    case SPV_OP_COMPOSITE_EXTRACT:
    case SPV_OP_CONVERT_FTOS:
    case SPV_OP_CONVERT_STOF:
    case SPV_OP_FCONVERT:
    case SPV_OP_BITCAST:
    case SPV_OP_FNEGATE:
    case SPV_OP_IADD:
    case SPV_OP_FADD:
    case SPV_OP_ISUB:
    case SPV_OP_FSUB:
    case SPV_OP_IMUL:
    case SPV_OP_FMUL:
    case SPV_OP_FDIV:
    case SPV_OP_LOGICAL_OR:
    case SPV_OP_LOGICAL_AND:
    case SPV_OP_LOGICAL_NOT:
    case SPV_OP_SELECT:
    case SPV_OP_IEQUAL:
    case SPV_OP_INOT_EQUAL:
    case SPV_OP_SGT:
    case SPV_OP_UGTE:
    case SPV_OP_SGTE:
    case SPV_OP_SLT:
    case SPV_OP_FORD_EQ:
    case SPV_OP_FORD_LT:
    case SPV_OP_FORD_GT:
    case SPV_OP_FORD_LTE:
    case SPV_OP_FORD_GTE:
    case SPV_OP_SHIFT_RIGHT_LOG:
    case SPV_OP_SHIFT_RIGHT_ARITH:
    case SPV_OP_SHIFT_LEFT_LOG:
    case SPV_OP_BITWISE_OR:
    case SPV_OP_BITWISE_AND:
    case SPV_OP_EXT_INST:
    case SPV_OP_PHI:
    case SPV_OP_SELECTION_MERGE:
    case SPV_OP_BRANCH:
    case SPV_OP_BRANCH_CONDITIONAL:
    case SPV_OP_SWITCH:
    case SPV_OP_RETURN:
    case SPV_OP_FUNCTION_END:
        return 1;
    default:
        return 0;
    }
}

static int spv_glsl_ext_valid(uint32_t ext_op) {
    switch (ext_op) {
    case GLSL_STD_450_FABS:
    case GLSL_STD_450_FLOOR:
    case GLSL_STD_450_SQRT:
    case GLSL_STD_450_FMIN:
    case GLSL_STD_450_FMAX:
    case GLSL_STD_450_FREXP_STRUCT:
    case GLSL_STD_450_LDEXP:
        return 1;
    default:
        return 0;
    }
}

int eshkol_spirv_validate_words(
    const uint32_t* words,
    size_t word_count,
    char* err_buf,
    size_t err_cap
) {
    if (err_buf && err_cap > 0u) err_buf[0] = '\0';
    if (!words || word_count < 5u) {
        spv_set_err(err_buf, err_cap, "SPIR-V buffer null or shorter than 5-word header");
        return 0;
    }
    if (words[0] != SPV_MAGIC) {
        spv_set_err(err_buf, err_cap, "invalid SPIR-V magic (expected 0x07230203)");
        return 0;
    }
    uint32_t ver = words[1];
    uint32_t major = (ver >> 16u) & 0xFFu;
    uint32_t minor = (ver >> 8u) & 0xFFu;
    if (major != 1u || minor > 6u || (ver & 0xFF0000FFu) != 0u) {
        spv_set_err(err_buf, err_cap, "invalid SPIR-V version word");
        return 0;
    }
    uint32_t bound = words[3];
    if (bound < 2u || bound > 1048576u) {
        spv_set_err(err_buf, err_cap, "invalid SPIR-V ID bound");
        return 0;
    }
    if (words[4] != 0u) {
        spv_set_err(err_buf, err_cap, "SPIR-V reserved schema word must be 0");
        return 0;
    }

    uint8_t* defined = (uint8_t*)calloc((size_t)bound, 1u);
    uint8_t* is_label = (uint8_t*)calloc((size_t)bound, 1u);
    int32_t* def_block = (int32_t*)malloc((size_t)bound * sizeof(int32_t));
    uint32_t* def_order = (uint32_t*)calloc((size_t)bound, sizeof(uint32_t));
    if (!defined || !is_label || !def_block || !def_order) {
        free(defined); free(is_label); free(def_block); free(def_order);
        spv_set_err(err_buf, err_cap, "OOM allocating validator tables");
        return 0;
    }
    for (uint32_t i = 0; i < bound; ++i) def_block[i] = -2; /* -2 = undef, -1 = module scope */

    int has_cap_shader = 0, has_cap_f64 = 0, has_glsl_ext = 0;
    int has_mem_model = 0, has_entry = 0, has_local_size = 0;
    int has_binding0 = 0, has_binding1 = 0, has_binding2 = 0;
    int has_stride8 = 0, has_pc_block = 0;
    uint32_t glsl_ext_id = 0u;
    uint32_t pc_struct_id = 0u;
    uint32_t pc_offsets_mask = 0u;

    /* Basic-block / CFG tracking for Pass 1 & dominance verification */
    int in_function = 0;
    int has_function = 0;
    int in_block = 0;
    int expect_entry_label = 0;
    int block_has_non_var = 0;
    int block_has_non_phi = 0;
    int32_t cur_block = -1;
    int32_t num_blocks = 0;
    uint32_t block_label_id[SPV_MAX_VAL_BLOCKS];
    int32_t fn_start_block = 0;
    uint32_t inst_seq = 0u;

    #define VAL_FAIL(msg) do { \
        spv_set_err(err_buf, err_cap, (msg)); \
        free(defined); free(is_label); free(def_block); free(def_order); \
        return 0; \
    } while (0)

    /* Pass 1: Instruction bounds, strict section ordering, unique IDs, CFG skeleton */
    size_t pos = 5u;
    int section = 0; /* 0=cap,1=ext,2=mem,3=entry,4=mode,5=dbg,6=dec,7=types/vars,8=fn */
    while (pos < word_count) {
        uint32_t hdr = words[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (wc == 0u || pos + (size_t)wc > word_count) {
            VAL_FAIL("SPIR-V instruction word count out of bounds");
        }

        /* Section & function-nesting checks (NEVER silently treat unknown pre-fn op as section 8!) */
        int cur_sec = -1;
        switch (op) {
        case SPV_OP_CAPABILITY:
            if (in_function) VAL_FAIL("OpCapability inside OpFunction");
            if (wc != 2u) VAL_FAIL("bad OpCapability word count");
            cur_sec = 0;
            if (words[pos + 1u] == SPV_CAP_SHADER) has_cap_shader = 1;
            if (words[pos + 1u] == SPV_CAP_FLOAT64) has_cap_f64 = 1;
            break;
        case SPV_OP_EXT_INST_IMPORT: {
            if (in_function) VAL_FAIL("OpExtInstImport inside OpFunction");
            uint32_t next_w = 0u;
            if (wc < 3u || !spv_check_literal_str(words, pos, wc, 2u, "GLSL.std.450", &next_w) || next_w != wc) {
                VAL_FAIL("invalid OpExtInstImport (expected exact NUL-terminated GLSL.std.450)");
            }
            cur_sec = 1;
            has_glsl_ext = 1;
            glsl_ext_id = words[pos + 1u];
            break;
        }
        case SPV_OP_MEMORY_MODEL:
            if (in_function) VAL_FAIL("OpMemoryModel inside OpFunction");
            if (wc != 3u) VAL_FAIL("bad OpMemoryModel word count");
            cur_sec = 2;
            if (words[pos + 1u] == SPV_ADDR_LOGICAL && words[pos + 2u] == SPV_MEM_GLSL450) {
                has_mem_model = 1;
            }
            break;
        case SPV_OP_ENTRY_POINT: {
            if (in_function) VAL_FAIL("OpEntryPoint inside OpFunction");
            uint32_t next_w = 0u;
            if (wc < 4u || !spv_check_literal_str(words, pos, wc, 3u, "main", &next_w)) {
                VAL_FAIL("invalid OpEntryPoint (expected exact NUL-terminated main)");
            }
            cur_sec = 3;
            if (words[pos + 1u] == SPV_EXEC_GLCOMPUTE) has_entry = 1;
            break;
        }
        case SPV_OP_EXECUTION_MODE:
            if (in_function) VAL_FAIL("OpExecutionMode inside OpFunction");
            if (wc < 3u) VAL_FAIL("truncated OpExecutionMode");
            cur_sec = 4;
            if (wc == 6u && words[pos + 2u] == SPV_MODE_LOCAL_SIZE &&
                words[pos + 3u] == 256u && words[pos + 4u] == 1u && words[pos + 5u] == 1u) {
                has_local_size = 1;
            }
            break;
        case SPV_OP_NAME: {
            if (in_function) VAL_FAIL("OpName inside OpFunction");
            uint32_t next_w = 0u;
            if (wc < 3u || !spv_check_literal_str(words, pos, wc, 2u, NULL, &next_w) || next_w != wc) {
                VAL_FAIL("malformed OpName literal string");
            }
            cur_sec = 5;
            break;
        }
        case SPV_OP_MEMBER_NAME: {
            if (in_function) VAL_FAIL("OpMemberName inside OpFunction");
            uint32_t next_w = 0u;
            if (wc < 4u || !spv_check_literal_str(words, pos, wc, 3u, NULL, &next_w) || next_w != wc) {
                VAL_FAIL("malformed OpMemberName literal string");
            }
            cur_sec = 5;
            break;
        }
        case SPV_OP_DECORATE:
            if (in_function) VAL_FAIL("OpDecorate inside OpFunction");
            if (wc < 3u) VAL_FAIL("truncated OpDecorate");
            cur_sec = 6;
            if (wc >= 4u && words[pos + 2u] == SPV_DEC_BINDING) {
                if (words[pos + 3u] == 0u) has_binding0 = 1;
                if (words[pos + 3u] == 1u) has_binding1 = 1;
                if (words[pos + 3u] == 2u) has_binding2 = 1;
            }
            if (wc >= 4u && words[pos + 2u] == SPV_DEC_ARRAY_STRIDE && words[pos + 3u] == 8u) {
                has_stride8 = 1;
            }
            if (wc >= 3u && words[pos + 2u] == SPV_DEC_BLOCK) {
                has_pc_block = 1;
                pc_struct_id = words[pos + 1u];
            }
            break;
        case SPV_OP_MEMBER_DECORATE:
            if (in_function) VAL_FAIL("OpMemberDecorate inside OpFunction");
            if (wc < 4u) VAL_FAIL("truncated OpMemberDecorate");
            cur_sec = 6;
            if (wc == 5u && words[pos + 1u] == pc_struct_id && words[pos + 3u] == SPV_DEC_OFFSET) {
                uint32_t m_idx = words[pos + 2u];
                uint32_t off = words[pos + 4u];
                if (m_idx == 0u && off == 0u) pc_offsets_mask |= 1u;
                if (m_idx == 1u && off == 8u) pc_offsets_mask |= 2u;
                if (m_idx == 2u && off == 12u) pc_offsets_mask |= 4u;
                if (m_idx == 3u && off == 16u) pc_offsets_mask |= 8u;
                if (m_idx == 4u && off == 20u) pc_offsets_mask |= 16u;
            }
            break;
        case SPV_OP_TYPE_VOID:
        case SPV_OP_TYPE_BOOL:
            if (in_function) VAL_FAIL("type declaration inside OpFunction");
            if (wc != 2u) VAL_FAIL("bad OpTypeVoid/Bool word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_INT:
            if (in_function) VAL_FAIL("OpTypeInt inside OpFunction");
            if (wc != 4u) VAL_FAIL("bad OpTypeInt word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_FLOAT:
            if (in_function) VAL_FAIL("OpTypeFloat inside OpFunction");
            if (wc != 3u) VAL_FAIL("bad OpTypeFloat word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_VECTOR:
            if (in_function) VAL_FAIL("OpTypeVector inside OpFunction");
            if (wc != 4u) VAL_FAIL("bad OpTypeVector word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_RUNTIME_ARRAY:
            if (in_function) VAL_FAIL("OpTypeRuntimeArray inside OpFunction");
            if (wc != 3u) VAL_FAIL("bad OpTypeRuntimeArray word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_STRUCT:
            if (in_function) VAL_FAIL("OpTypeStruct inside OpFunction");
            if (wc < 2u) VAL_FAIL("bad OpTypeStruct word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_POINTER:
            if (in_function) VAL_FAIL("OpTypePointer inside OpFunction");
            if (wc != 4u) VAL_FAIL("bad OpTypePointer word count");
            cur_sec = 7;
            break;
        case SPV_OP_TYPE_FUNCTION:
            if (in_function) VAL_FAIL("OpTypeFunction inside OpFunction");
            if (wc < 3u) VAL_FAIL("bad OpTypeFunction word count");
            cur_sec = 7;
            break;
        case SPV_OP_CONSTANT:
            if (in_function) VAL_FAIL("OpConstant inside OpFunction");
            if (wc < 4u) VAL_FAIL("bad OpConstant word count");
            cur_sec = 7;
            break;
        case SPV_OP_VARIABLE:
            if (wc != 4u && wc != 5u) VAL_FAIL("bad OpVariable word count");
            cur_sec = in_function ? 8 : 7;
            if (in_function) {
                if (!in_block) VAL_FAIL("OpVariable outside basic block");
                if (cur_block != fn_start_block || block_has_non_var) {
                    VAL_FAIL("Function-scope OpVariable must appear at start of entry block");
                }
            }
            break;
        case SPV_OP_FUNCTION:
            if (in_function) VAL_FAIL("nested OpFunction not allowed");
            if (wc != 5u) VAL_FAIL("bad OpFunction word count");
            cur_sec = 8;
            in_function = 1;
            has_function = 1;
            in_block = 0;
            expect_entry_label = 1;
            fn_start_block = num_blocks;
            break;
        default:
            if (!in_function || !spv_is_fn_body_op(op)) {
                VAL_FAIL("unknown or misplaced SPIR-V opcode outside valid OpFunction body");
            }
            cur_sec = 8;
            break;
        }

        if (cur_sec < section) {
            VAL_FAIL("SPIR-V logical section ordering violated");
        }
        section = cur_sec;

        /* Basic block / CFG skeleton checks inside OpFunction */
        if (in_function && op != SPV_OP_FUNCTION) {
            if (op == SPV_OP_FUNCTION_END) {
                if (wc != 1u) VAL_FAIL("bad OpFunctionEnd word count");
                if (expect_entry_label) VAL_FAIL("OpFunction has no entry OpLabel");
                if (in_block) VAL_FAIL("OpFunctionEnd before basic block terminator");
                in_function = 0;
                cur_block = -1;
            } else if (op == SPV_OP_LABEL) {
                if (wc != 2u) VAL_FAIL("bad OpLabel word count");
                if (in_block) VAL_FAIL("OpLabel encountered before terminating previous basic block");
                if (num_blocks >= SPV_MAX_VAL_BLOCKS) VAL_FAIL("validator basic block limit exceeded");
                uint32_t lid = words[pos + 1u];
                if (lid == 0u || lid >= bound) VAL_FAIL("OpLabel ID out of bounds");
                is_label[lid] = 1u;
                cur_block = num_blocks;
                block_label_id[num_blocks++] = lid;
                in_block = 1;
                expect_entry_label = 0;
                block_has_non_var = 0;
                block_has_non_phi = 0;
            } else {
                if (!in_block) VAL_FAIL("instruction inside OpFunction outside OpLabel basic block");
                if (op != SPV_OP_VARIABLE) block_has_non_var = 1;
                if (op == SPV_OP_PHI) {
                    if (block_has_non_phi) VAL_FAIL("OpPhi must precede non-OpPhi instructions in block");
                } else if (op != SPV_OP_VARIABLE) {
                    block_has_non_phi = 1;
                }
                if (spv_is_terminator(op)) {
                    in_block = 0;
                }
            }
        }

        /* Result ID registration with block + sequence provenance */
        int rpos = spv_op_result_pos(op);
        if (rpos > 0) {
            if ((uint32_t)rpos >= wc) VAL_FAIL("SPIR-V instruction missing result ID");
            uint32_t rid = words[pos + (size_t)rpos];
            if (rid == 0u || rid >= bound) VAL_FAIL("SPIR-V result ID out of [1, bound-1]");
            if (defined[rid]) VAL_FAIL("duplicate SPIR-V SSA result ID");
            defined[rid] = 1u;
            def_block[rid] = (in_function && op != SPV_OP_FUNCTION) ? cur_block : -1;
            def_order[rid] = inst_seq;
        }

        inst_seq++;
        pos += (size_t)wc;
    }

    if (in_function || !has_function) {
        VAL_FAIL("unclosed or missing OpFunction / OpFunctionEnd");
    }
    if (!has_cap_shader || !has_cap_f64 || !has_glsl_ext || !has_mem_model ||
        !has_entry || !has_local_size || !has_binding0 || !has_binding1 ||
        !has_binding2 || !has_stride8 || !has_pc_block || pc_offsets_mask != 0x1Fu) {
        VAL_FAIL("missing required SPIR-V 1.3 Vulkan compute/PushElementwise invariants");
    }

    /* Build predecessor bitsets & compute exact block dominators (supports up to 256 blocks) */
    uint64_t preds[SPV_MAX_VAL_BLOCKS][4];
    uint64_t doms[SPV_MAX_VAL_BLOCKS][4];
    memset(preds, 0, sizeof(preds));
    memset(doms, 0, sizeof(doms));

    /* Pass 2A: Collect CFG edges & validate every opcode's exact wc + ID/label references */
    pos = 5u;
    cur_block = -1;
    in_function = 0;
    inst_seq = 0u;

    #define REQUIRE_WC_EQ(n) do { if (wc != (uint32_t)(n)) VAL_FAIL("SPIR-V instruction exact word count mismatch"); } while (0)
    #define REQUIRE_WC_GE(n) do { if (wc < (uint32_t)(n)) VAL_FAIL("SPIR-V instruction truncated word count"); } while (0)
    #define CHECK_ID(idx_expr) do { \
        if ((uint32_t)(idx_expr) >= wc) VAL_FAIL("SPIR-V operand index out of instruction word count"); \
        uint32_t _id = words[pos + (size_t)(idx_expr)]; \
        if (_id == 0u || _id >= bound || !defined[_id]) VAL_FAIL("SPIR-V instruction references undefined SSA ID"); \
    } while (0)
    #define CHECK_LABEL(idx_expr) do { \
        CHECK_ID(idx_expr); \
        uint32_t _lid = words[pos + (size_t)(idx_expr)]; \
        if (!is_label[_lid]) VAL_FAIL("SPIR-V branch/merge/phi target is not an OpLabel"); \
    } while (0)
    #define ADD_EDGE(from_b, to_lid) do { \
        int32_t _tb = -1; \
        for (int32_t _bi = 0; _bi < num_blocks; ++_bi) { \
            if (block_label_id[_bi] == (to_lid)) { _tb = _bi; break; } \
        } \
        if (_tb < 0 || (from_b) < 0) VAL_FAIL("CFG edge references unknown block"); \
        preds[_tb][(from_b) >> 6] |= (1ull << ((from_b) & 63)); \
    } while (0)

    while (pos < word_count) {
        uint32_t hdr = words[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;

        if (op == SPV_OP_FUNCTION) { in_function = 1; }
        else if (op == SPV_OP_FUNCTION_END) { in_function = 0; cur_block = -1; }
        else if (op == SPV_OP_LABEL) {
            uint32_t lid = words[pos + 1u];
            for (int32_t bi = 0; bi < num_blocks; ++bi) {
                if (block_label_id[bi] == lid) { cur_block = bi; break; }
            }
        }

        switch (op) {
        case SPV_OP_NAME:
            REQUIRE_WC_GE(3u);
            CHECK_ID(1u);
            break;
        case SPV_OP_MEMBER_NAME:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            break;
        case SPV_OP_EXECUTION_MODE:
        case SPV_OP_DECORATE:
            REQUIRE_WC_GE(3u);
            CHECK_ID(1u);
            break;
        case SPV_OP_MEMBER_DECORATE:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            break;
        case SPV_OP_SELECTION_MERGE:
            REQUIRE_WC_EQ(3u);
            CHECK_LABEL(1u);
            break;
        case SPV_OP_BRANCH:
            REQUIRE_WC_EQ(2u);
            CHECK_LABEL(1u);
            ADD_EDGE(cur_block, words[pos + 1u]);
            break;
        case SPV_OP_ENTRY_POINT: {
            REQUIRE_WC_GE(4u);
            CHECK_ID(2u);
            uint32_t next_w = 0u;
            if (!spv_check_literal_str(words, pos, wc, 3u, "main", &next_w)) {
                VAL_FAIL("malformed OpEntryPoint name");
            }
            for (uint32_t k = next_w; k < wc; ++k) CHECK_ID(k);
            break;
        }
        case SPV_OP_EXT_INST:
            REQUIRE_WC_GE(5u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            if (words[pos + 3u] != glsl_ext_id || !spv_glsl_ext_valid(words[pos + 4u])) {
                VAL_FAIL("invalid GLSL.std.450 extended instruction");
            }
            for (uint32_t k = 5u; k < wc; ++k) CHECK_ID(k);
            break;
        case SPV_OP_TYPE_VECTOR:
            REQUIRE_WC_EQ(4u);
            CHECK_ID(2u);
            break;
        case SPV_OP_TYPE_RUNTIME_ARRAY:
            REQUIRE_WC_EQ(3u);
            CHECK_ID(2u);
            break;
        case SPV_OP_TYPE_STRUCT:
            REQUIRE_WC_GE(2u);
            for (uint32_t k = 2u; k < wc; ++k) CHECK_ID(k);
            break;
        case SPV_OP_TYPE_FUNCTION:
            REQUIRE_WC_GE(3u);
            for (uint32_t k = 2u; k < wc; ++k) CHECK_ID(k);
            break;
        case SPV_OP_TYPE_POINTER:
            REQUIRE_WC_EQ(4u);
            CHECK_ID(3u);
            break;
        case SPV_OP_CONSTANT:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            break;
        case SPV_OP_VARIABLE:
            if (wc != 4u && wc != 5u) VAL_FAIL("bad OpVariable word count");
            CHECK_ID(1u);
            if (wc == 5u) CHECK_ID(4u);
            break;
        case SPV_OP_FUNCTION:
            REQUIRE_WC_EQ(5u);
            CHECK_ID(1u);
            CHECK_ID(4u);
            break;
        case SPV_OP_LOAD:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            break;
        case SPV_OP_COMPOSITE_EXTRACT:
            REQUIRE_WC_GE(5u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            break;
        case SPV_OP_COMPOSITE_CONSTRUCT:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            for (uint32_t k = 3u; k < wc; ++k) CHECK_ID(k);
            break;
        case SPV_OP_CONVERT_FTOS:
        case SPV_OP_CONVERT_STOF:
        case SPV_OP_FCONVERT:
        case SPV_OP_BITCAST:
        case SPV_OP_FNEGATE:
        case SPV_OP_LOGICAL_NOT:
            REQUIRE_WC_EQ(4u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            break;
        case SPV_OP_STORE:
            REQUIRE_WC_GE(3u);
            CHECK_ID(1u);
            CHECK_ID(2u);
            break;
        case SPV_OP_ACCESS_CHAIN:
            REQUIRE_WC_GE(4u);
            CHECK_ID(1u);
            for (uint32_t k = 3u; k < wc; ++k) CHECK_ID(k);
            break;
        case SPV_OP_IADD:
        case SPV_OP_FADD:
        case SPV_OP_ISUB:
        case SPV_OP_FSUB:
        case SPV_OP_IMUL:
        case SPV_OP_FMUL:
        case SPV_OP_FDIV:
        case SPV_OP_LOGICAL_OR:
        case SPV_OP_LOGICAL_AND:
        case SPV_OP_IEQUAL:
        case SPV_OP_INOT_EQUAL:
        case SPV_OP_SGT:
        case SPV_OP_UGTE:
        case SPV_OP_SGTE:
        case SPV_OP_SLT:
        case SPV_OP_FORD_EQ:
        case SPV_OP_FORD_LT:
        case SPV_OP_FORD_GT:
        case SPV_OP_FORD_LTE:
        case SPV_OP_FORD_GTE:
        case SPV_OP_SHIFT_RIGHT_LOG:
        case SPV_OP_SHIFT_RIGHT_ARITH:
        case SPV_OP_SHIFT_LEFT_LOG:
        case SPV_OP_BITWISE_OR:
        case SPV_OP_BITWISE_AND:
            REQUIRE_WC_EQ(5u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            CHECK_ID(4u);
            break;
        case SPV_OP_SELECT:
            REQUIRE_WC_EQ(6u);
            CHECK_ID(1u);
            CHECK_ID(3u);
            CHECK_ID(4u);
            CHECK_ID(5u);
            break;
        case SPV_OP_PHI:
            REQUIRE_WC_GE(5u);
            if (((wc - 3u) % 2u) != 0u) VAL_FAIL("OpPhi requires (value, block) operand pairs");
            CHECK_ID(1u);
            for (uint32_t k = 3u; k < wc; k += 2u) {
                CHECK_ID(k);
                CHECK_LABEL(k + 1u);
            }
            break;
        case SPV_OP_BRANCH_CONDITIONAL:
            if (wc != 4u && wc != 6u) VAL_FAIL("bad OpBranchConditional word count");
            CHECK_ID(1u);
            CHECK_LABEL(2u);
            CHECK_LABEL(3u);
            ADD_EDGE(cur_block, words[pos + 2u]);
            ADD_EDGE(cur_block, words[pos + 3u]);
            break;
        case SPV_OP_SWITCH:
            REQUIRE_WC_GE(3u);
            if (((wc - 3u) % 2u) != 0u) VAL_FAIL("OpSwitch requires (literal, label) operand pairs ((wc - 3) % 2 == 0)");
            CHECK_ID(1u);
            CHECK_LABEL(2u);
            ADD_EDGE(cur_block, words[pos + 2u]);
            for (uint32_t k = 4u; k < wc; k += 2u) {
                CHECK_LABEL(k);
                ADD_EDGE(cur_block, words[pos + k]);
            }
            break;
        default:
            break;
        }
        inst_seq++;
        pos += (size_t)wc;
    }

    /* Compute iterative CFG dominators for all basic blocks */
    if (num_blocks > 0) {
        doms[0][0] = 1ull;
        for (int32_t b = 1; b < num_blocks; ++b) {
            for (int w = 0; w < 4; ++w) doms[b][w] = ~0ull;
        }
        int changed = 1;
        while (changed) {
            changed = 0;
            for (int32_t b = 1; b < num_blocks; ++b) {
                uint64_t nd[4] = { ~0ull, ~0ull, ~0ull, ~0ull };
                int has_p = 0;
                for (int32_t p = 0; p < num_blocks; ++p) {
                    if (preds[b][p >> 6] & (1ull << (p & 63))) {
                        has_p = 1;
                        for (int w = 0; w < 4; ++w) nd[w] &= doms[p][w];
                    }
                }
                if (!has_p) {
                    for (int w = 0; w < 4; ++w) nd[w] = 0ull;
                }
                nd[b >> 6] |= (1ull << (b & 63));
                for (int w = 0; w < 4; ++w) {
                    if (nd[w] != doms[b][w]) {
                        doms[b][w] = nd[w];
                        changed = 1;
                    }
                }
            }
        }
    }

    /* Pass 2B: Verify SSA dominance for every operand inside function blocks */
    #define CHECK_DOM(idx_expr) do { \
        uint32_t _oid = words[pos + (size_t)(idx_expr)]; \
        int32_t _db = def_block[_oid]; \
        if (_db >= 0) { \
            if (_db == cur_block) { \
                if (def_order[_oid] >= inst_seq) VAL_FAIL("SPIR-V SSA operand used before definition in same block"); \
            } else if (!(doms[cur_block][_db >> 6] & (1ull << (_db & 63)))) { \
                VAL_FAIL("SPIR-V SSA operand does not dominate use"); \
            } \
        } \
    } while (0)

    pos = 5u;
    cur_block = -1;
    inst_seq = 0u;
    while (pos < word_count) {
        uint32_t hdr = words[pos];
        uint32_t wc = hdr >> 16u;
        uint32_t op = hdr & 0xFFFFu;
        if (op == SPV_OP_LABEL) {
            uint32_t lid = words[pos + 1u];
            for (int32_t bi = 0; bi < num_blocks; ++bi) {
                if (block_label_id[bi] == lid) { cur_block = bi; break; }
            }
        } else if (op == SPV_OP_FUNCTION_END) {
            cur_block = -1;
        } else if (cur_block >= 0) {
            switch (op) {
            case SPV_OP_LOAD:
            case SPV_OP_COMPOSITE_EXTRACT:
            case SPV_OP_CONVERT_FTOS:
            case SPV_OP_CONVERT_STOF:
            case SPV_OP_FCONVERT:
            case SPV_OP_BITCAST:
            case SPV_OP_FNEGATE:
            case SPV_OP_LOGICAL_NOT:
                CHECK_DOM(3u);
                break;
            case SPV_OP_STORE:
                CHECK_DOM(1u);
                CHECK_DOM(2u);
                break;
            case SPV_OP_ACCESS_CHAIN:
            case SPV_OP_COMPOSITE_CONSTRUCT:
                for (uint32_t k = 3u; k < wc; ++k) CHECK_DOM(k);
                break;
            case SPV_OP_EXT_INST:
                for (uint32_t k = 5u; k < wc; ++k) CHECK_DOM(k);
                break;
            case SPV_OP_IADD:
            case SPV_OP_FADD:
            case SPV_OP_ISUB:
            case SPV_OP_FSUB:
            case SPV_OP_IMUL:
            case SPV_OP_FMUL:
            case SPV_OP_FDIV:
            case SPV_OP_LOGICAL_OR:
            case SPV_OP_LOGICAL_AND:
            case SPV_OP_IEQUAL:
            case SPV_OP_INOT_EQUAL:
            case SPV_OP_SGT:
            case SPV_OP_UGTE:
            case SPV_OP_SGTE:
            case SPV_OP_SLT:
            case SPV_OP_FORD_EQ:
            case SPV_OP_FORD_LT:
            case SPV_OP_FORD_GT:
            case SPV_OP_FORD_LTE:
            case SPV_OP_FORD_GTE:
            case SPV_OP_SHIFT_RIGHT_LOG:
            case SPV_OP_SHIFT_RIGHT_ARITH:
            case SPV_OP_SHIFT_LEFT_LOG:
            case SPV_OP_BITWISE_OR:
            case SPV_OP_BITWISE_AND:
                CHECK_DOM(3u);
                CHECK_DOM(4u);
                break;
            case SPV_OP_SELECT:
                CHECK_DOM(3u);
                CHECK_DOM(4u);
                CHECK_DOM(5u);
                break;
            case SPV_OP_BRANCH_CONDITIONAL:
            case SPV_OP_SWITCH:
                CHECK_DOM(1u);
                break;
            case SPV_OP_PHI:
                /* Verify each OpPhi incoming block is an actual CFG predecessor of cur_block
                 * and that its incoming value dominates that predecessor block. */
                for (uint32_t k = 3u; k < wc; k += 2u) {
                    uint32_t val_id = words[pos + (size_t)k];
                    uint32_t pred_lid = words[pos + (size_t)(k + 1u)];
                    int32_t pb = -1;
                    for (int32_t bi = 0; bi < num_blocks; ++bi) {
                        if (block_label_id[bi] == pred_lid) { pb = bi; break; }
                    }
                    if (pb < 0 || !(preds[cur_block][pb >> 6] & (1ull << (pb & 63)))) {
                        VAL_FAIL("OpPhi incoming label is not a predecessor of current block");
                    }
                    int32_t db = def_block[val_id];
                    if (db >= 0 && !(doms[pb][db >> 6] & (1ull << (db & 63)))) {
                        VAL_FAIL("OpPhi incoming value does not dominate its predecessor block");
                    }
                }
                break;
            default:
                break;
            }
        }
        inst_seq++;
        pos += (size_t)wc;
    }

    #undef CHECK_DOM
    #undef ADD_EDGE
    #undef CHECK_LABEL
    #undef CHECK_ID
    #undef REQUIRE_WC_GE
    #undef REQUIRE_WC_EQ
    #undef VAL_FAIL

    free(defined);
    free(is_label);
    free(def_block);
    free(def_order);
    return 1;
}
