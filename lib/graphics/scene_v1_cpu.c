/**
 * @file scene_v1_cpu.c
 * @brief ADR-0070 Eshkol OS K5 Layer-0 Scene Graph Validator, Lock-Free SPSC
 *        Ring Buffer, and Tier-3 Zero-PJRT C99/C11 CPU Tile Rasterizer.
 *
 * Pure C11 with ZERO LLVM, MLIR, StableHLO, PJRT, XLA, or GPU dependencies,
 * and ZERO heap allocations (stack-resident 16x16 tile & SSA register buffers).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/graphics/scene_v1.h>

#include <math.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* ── Overflow-Safe Arithmetic & Alignment-Safe Wire Readers ─────────────── */

static bool mul_overflow_size(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

static bool add_overflow_size(size_t a, size_t b, size_t* out) {
    if (b > SIZE_MAX - a) {
        return true;
    }
    *out = a + b;
    return false;
}

typedef struct scene_view {
    EshkolSceneHeader hdr;
    const uint8_t*    nodes_ptr;
    const uint8_t*    ops_ptr;
    const uint8_t*    strips_ptr;
    const uint8_t*    xforms_ptr;
    const uint8_t*    params_ptr;
} SceneView;

static EshkolSceneHeader read_header(const uint8_t* base) {
    EshkolSceneHeader h;
    memcpy(&h, base, sizeof(h));
    return h;
}

static EshkolSceneNode read_node(const SceneView* v, uint32_t idx) {
    EshkolSceneNode n;
    memcpy(&n, v->nodes_ptr + (size_t)idx * sizeof(EshkolSceneNode), sizeof(n));
    return n;
}

static EshkolSdfTapeOp read_tape_op(const SceneView* v, uint32_t idx) {
    EshkolSdfTapeOp op;
    memcpy(&op, v->ops_ptr + (size_t)idx * sizeof(EshkolSdfTapeOp), sizeof(op));
    return op;
}

static EshkolSparseStrip read_strip(const SceneView* v, uint32_t idx) {
    EshkolSparseStrip s;
    memcpy(&s, v->strips_ptr + (size_t)idx * sizeof(EshkolSparseStrip), sizeof(s));
    return s;
}

static EshkolSceneXform read_xform(const SceneView* v, uint32_t idx) {
    EshkolSceneXform x;
    memcpy(&x, v->xforms_ptr + (size_t)idx * sizeof(EshkolSceneXform), sizeof(x));
    return x;
}

static float read_param(const SceneView* v, uint32_t idx) {
    float p;
    memcpy(&p, v->params_ptr + (size_t)idx * sizeof(float), sizeof(p));
    return p;
}

static bool floats_finite4(const float f[4]) {
    return isfinite(f[0]) && isfinite(f[1]) && isfinite(f[2]) && isfinite(f[3]);
}

static bool reg_is_unused(uint16_t reg) {
    return reg == 0u || reg == (uint16_t)ESHKOL_REG_NONE;
}

/* Returns 0, 1, or 2 for valid opcodes; -1 for unknown/disallowed opcodes. */
static int tape_op_arity(uint16_t op) {
    switch (op) {
        case ESDF_OP_CONST:
        case ESDF_OP_COORD_X:
        case ESDF_OP_COORD_Y:
        case ESDF_OP_PARAM:
            return 0;
        case ESDF_OP_SQRT:
        case ESDF_OP_ABS:
        case ESDF_OP_NEG:
            return 1;
        case ESDF_OP_ADD:
        case ESDF_OP_SUB:
        case ESDF_OP_MUL:
        case ESDF_OP_MIN:
        case ESDF_OP_MAX:
        case ESDF_OP_SMOOTH_MIN:
        case ESDF_OP_CIRCLE_SDF:
        case ESDF_OP_BOX_SDF:
            return 2;
        default:
            return -1;
    }
}

int eshkol_scene_v1_required_bytes(const EshkolSceneHeader* hdr, size_t* out_bytes) {
    if (!hdr || !out_bytes) {
        return ESHKOL_SCENE_ERR_NULL;
    }

    size_t total = sizeof(EshkolSceneHeader);
    size_t sec = 0;

    if (mul_overflow_size((size_t)hdr->node_count, sizeof(EshkolSceneNode), &sec) ||
        add_overflow_size(total, sec, &total)) {
        return ESHKOL_SCENE_ERR_OVERFLOW;
    }
    if (mul_overflow_size((size_t)hdr->tape_op_count, sizeof(EshkolSdfTapeOp), &sec) ||
        add_overflow_size(total, sec, &total)) {
        return ESHKOL_SCENE_ERR_OVERFLOW;
    }
    if (mul_overflow_size((size_t)hdr->strip_count, sizeof(EshkolSparseStrip), &sec) ||
        add_overflow_size(total, sec, &total)) {
        return ESHKOL_SCENE_ERR_OVERFLOW;
    }
    if (mul_overflow_size((size_t)hdr->xform_count, sizeof(EshkolSceneXform), &sec) ||
        add_overflow_size(total, sec, &total)) {
        return ESHKOL_SCENE_ERR_OVERFLOW;
    }
    if (mul_overflow_size((size_t)hdr->param_count, sizeof(float), &sec) ||
        add_overflow_size(total, sec, &total)) {
        return ESHKOL_SCENE_ERR_OVERFLOW;
    }

    *out_bytes = total;
    return ESHKOL_SCENE_OK;
}

static void init_scene_view(const uint8_t* base, const EshkolSceneHeader* hdr, SceneView* v) {
    v->hdr = *hdr;
    const uint8_t* p = base + sizeof(EshkolSceneHeader);
    v->nodes_ptr = p;
    p += (size_t)hdr->node_count * sizeof(EshkolSceneNode);
    v->ops_ptr = p;
    p += (size_t)hdr->tape_op_count * sizeof(EshkolSdfTapeOp);
    v->strips_ptr = p;
    p += (size_t)hdr->strip_count * sizeof(EshkolSparseStrip);
    v->xforms_ptr = p;
    p += (size_t)hdr->xform_count * sizeof(EshkolSceneXform);
    v->params_ptr = p;
}

/* ── O(N) Fail-Closed Validator ─────────────────────────────────────────── */

static int validate_tape_op_arity(const EshkolSdfTapeOp* op, uint32_t limit_reg) {
    int arity = tape_op_arity(op->op);
    if (arity < 0) {
        return ESHKOL_SCENE_ERR_BAD_TAPE_OP;
    }
    if (!isfinite(op->imm_f32)) {
        return ESHKOL_SCENE_ERR_MALFORMED;
    }
    if (op->dst_reg >= ESHKOL_SCENE_MAX_TAPE_REGS) {
        return ESHKOL_SCENE_ERR_BAD_TAPE_REG;
    }
    if (arity == 0) {
        if (!reg_is_unused(op->lhs_reg) || !reg_is_unused(op->rhs_reg)) {
            return ESHKOL_SCENE_ERR_BAD_TAPE_REG;
        }
    } else if (arity == 1) {
        if ((uint32_t)op->lhs_reg >= limit_reg || !reg_is_unused(op->rhs_reg)) {
            return ESHKOL_SCENE_ERR_BAD_TAPE_REG;
        }
    } else {
        if ((uint32_t)op->lhs_reg >= limit_reg || (uint32_t)op->rhs_reg >= limit_reg) {
            return ESHKOL_SCENE_ERR_BAD_TAPE_REG;
        }
    }
    return ESHKOL_SCENE_OK;
}

int eshkol_scene_v1_validate(const void* scene_buf,
                             size_t scene_bytes,
                             const EshkolSceneValidateOpts* opts) {
    if (!scene_buf) {
        return ESHKOL_SCENE_ERR_NULL;
    }
    if (scene_bytes < sizeof(EshkolSceneHeader)) {
        return ESHKOL_SCENE_ERR_TRUNCATED;
    }

    const uint8_t* base = (const uint8_t*)scene_buf;
    EshkolSceneHeader hdr = read_header(base);

    if (hdr.magic[0] != ESHKOL_SCENE_MAGIC_0 ||
        hdr.magic[1] != ESHKOL_SCENE_MAGIC_1 ||
        hdr.magic[2] != ESHKOL_SCENE_MAGIC_2 ||
        hdr.magic[3] != ESHKOL_SCENE_MAGIC_3) {
        return ESHKOL_SCENE_ERR_BAD_MAGIC;
    }

    if (hdr.abi_version != ESHKOL_SCENE_ABI_VERSION) {
        return ESHKOL_SCENE_ERR_BAD_VERSION;
    }

    if (hdr.reserved0 != 0u || hdr.reserved1[0] != 0u || hdr.reserved1[1] != 0u) {
        return ESHKOL_SCENE_ERR_NONZERO_RESERVED;
    }

    if (hdr.frame_epoch == 0u) {
        return ESHKOL_SCENE_ERR_BAD_EPOCH;
    }
    if (opts && opts->last_frame_epoch != 0u && hdr.frame_epoch <= opts->last_frame_epoch) {
        return ESHKOL_SCENE_ERR_BAD_EPOCH;
    }

    uint32_t max_dim = (opts && opts->max_viewport_dim > 0u)
                           ? opts->max_viewport_dim
                           : ESHKOL_SCENE_DEFAULT_MAX_DIM;
    if (hdr.viewport_w == 0u || hdr.viewport_h == 0u ||
        hdr.viewport_w > max_dim || hdr.viewport_h > max_dim ||
        !isfinite(hdr.dpr) || hdr.dpr <= 0.0f) {
        return ESHKOL_SCENE_ERR_BAD_VIEWPORT;
    }

    size_t req_bytes = 0;
    int rc = eshkol_scene_v1_required_bytes(&hdr, &req_bytes);
    if (rc != ESHKOL_SCENE_OK) {
        return rc;
    }
    if (scene_bytes < req_bytes) {
        return ESHKOL_SCENE_ERR_TRUNCATED;
    }

    SceneView view;
    init_scene_view(base, &hdr, &view);

    /* Validate transforms and parameters are finite. */
    for (uint32_t x = 0; x < hdr.xform_count; ++x) {
        EshkolSceneXform xf = read_xform(&view, x);
        for (int k = 0; k < 6; ++k) {
            if (!isfinite(xf.m[k])) {
                return ESHKOL_SCENE_ERR_MALFORMED;
            }
        }
    }
    for (uint32_t p = 0; p < hdr.param_count; ++p) {
        if (!isfinite(read_param(&view, p))) {
            return ESHKOL_SCENE_ERR_MALFORMED;
        }
    }

    /* Validate all sparse strips reference a valid node index. */
    for (uint32_t s = 0; s < hdr.strip_count; ++s) {
        EshkolSparseStrip st = read_strip(&view, s);
        if (st.node_idx >= hdr.node_count) {
            return ESHKOL_SCENE_ERR_BAD_STRIP;
        }
    }

    /* Validate all tape ops globally for allowlisted opcodes and acyclic register refs. */
    for (uint32_t t = 0; t < hdr.tape_op_count; ++t) {
        EshkolSdfTapeOp op = read_tape_op(&view, t);
        rc = validate_tape_op_arity(&op, (uint32_t)op.dst_reg);
        if (rc != ESHKOL_SCENE_OK) {
            return rc;
        }
    }

    uint32_t allow_privileged = (opts != NULL) ? opts->allow_privileged_refs : 0u;

    /* Validate every node in O(N). */
    for (uint32_t i = 0; i < hdr.node_count; ++i) {
        EshkolSceneNode node = read_node(&view, i);

        if (node.kind < ESCENE_ROUNDED_QUAD || node.kind > ESCENE_SURFACE_REF) {
            return ESHKOL_SCENE_ERR_BAD_NODE_KIND;
        }
        if (node.kind == ESCENE_SURFACE_REF && !allow_privileged) {
            return ESHKOL_SCENE_ERR_PRIVILEGED_NODE;
        }

        /* Root-clip-safe acyclic clip hierarchy check:
         * clip_id == 0 is root/unclipped (valid even for i == 0).
         * clip_id > 0 must reference a strictly earlier ESCENE_CLIP_PUSH at (clip_id - 1). */
        if (node.clip_id != 0u) {
            uint32_t parent_idx = node.clip_id - 1u;
            if (parent_idx >= i) {
                return ESHKOL_SCENE_ERR_BAD_CLIP;
            }
            EshkolSceneNode parent = read_node(&view, parent_idx);
            if (parent.kind != ESCENE_CLIP_PUSH) {
                return ESHKOL_SCENE_ERR_BAD_CLIP;
            }
        }

        /* Transform index check. */
        if (hdr.xform_count == 0u) {
            if (node.xform_idx != 0u) {
                return ESHKOL_SCENE_ERR_BAD_XFORM;
            }
        } else if (node.xform_idx >= hdr.xform_count) {
            return ESHKOL_SCENE_ERR_BAD_XFORM;
        }

        if (!floats_finite4(node.bounds) ||
            !floats_finite4(node.color_rgba) ||
            !floats_finite4(node.radii_border)) {
            return ESHKOL_SCENE_ERR_MALFORMED;
        }

        if (node.kind == ESCENE_SDF2D_TAPE || node.kind == ESCENE_SDF3D_RAYMARCH) {
            if (node.payload_len == 0u || node.payload_len > ESHKOL_SCENE_MAX_TAPE_REGS) {
                return ESHKOL_SCENE_ERR_BAD_PAYLOAD_BOUNDS;
            }
            if (node.payload_offset > hdr.tape_op_count ||
                node.payload_len > hdr.tape_op_count - node.payload_offset) {
                return ESHKOL_SCENE_ERR_BAD_PAYLOAD_BOUNDS;
            }
            for (uint32_t local_i = 0; local_i < node.payload_len; ++local_i) {
                EshkolSdfTapeOp op = read_tape_op(&view, node.payload_offset + local_i);
                if ((uint32_t)op.dst_reg != local_i) {
                    return ESHKOL_SCENE_ERR_BAD_TAPE_REG;
                }
                rc = validate_tape_op_arity(&op, local_i);
                if (rc != ESHKOL_SCENE_OK) {
                    return rc;
                }
                if (op.op == ESDF_OP_PARAM ||
                    (op.op == ESDF_OP_BOX_SDF && (op.flags & ESDF_OP_FLAG_AUX_PARAM) != 0u)) {
                    if (node.param_base > hdr.param_count ||
                        (uint32_t)op.aux >= hdr.param_count - node.param_base) {
                        return ESHKOL_SCENE_ERR_BAD_PARAM_BOUNDS;
                    }
                }
            }
        } else if (node.kind == ESCENE_SPARSE_STRIP) {
            if (node.payload_offset > hdr.strip_count ||
                node.payload_len > hdr.strip_count - node.payload_offset) {
                return ESHKOL_SCENE_ERR_BAD_PAYLOAD_BOUNDS;
            }
            for (uint32_t s = 0; s < node.payload_len; ++s) {
                EshkolSparseStrip st = read_strip(&view, node.payload_offset + s);
                if (st.node_idx != i) {
                    return ESHKOL_SCENE_ERR_BAD_STRIP;
                }
            }
        }
    }

    return ESHKOL_SCENE_OK;
}

/* ── Interval Arithmetic for Fidget-Style Tile Pruning ──────────────────── */

typedef struct f32_interval {
    float lo;
    float hi;
} F32Interval;

static F32Interval iv_const(float c) {
    F32Interval r = { c, c };
    return r;
}

static F32Interval iv_add(F32Interval a, F32Interval b) {
    F32Interval r = { a.lo + b.lo, a.hi + b.hi };
    return r;
}

static F32Interval iv_sub(F32Interval a, F32Interval b) {
    F32Interval r = { a.lo - b.hi, a.hi - b.lo };
    return r;
}

static F32Interval iv_mul(F32Interval a, F32Interval b) {
    float p0 = a.lo * b.lo;
    float p1 = a.lo * b.hi;
    float p2 = a.hi * b.lo;
    float p3 = a.hi * b.hi;
    F32Interval r;
    r.lo = fminf(fminf(p0, p1), fminf(p2, p3));
    r.hi = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
    return r;
}

static F32Interval iv_sq(F32Interval a) {
    F32Interval r;
    if (a.lo >= 0.0f) {
        r.lo = a.lo * a.lo;
        r.hi = a.hi * a.hi;
    } else if (a.hi <= 0.0f) {
        r.lo = a.hi * a.hi;
        r.hi = a.lo * a.lo;
    } else {
        float m = fmaxf(-a.lo, a.hi);
        r.lo = 0.0f;
        r.hi = m * m;
    }
    return r;
}

static F32Interval iv_sqrt(F32Interval a) {
    F32Interval r;
    r.lo = sqrtf(fmaxf(0.0f, a.lo));
    r.hi = sqrtf(fmaxf(0.0f, a.hi));
    return r;
}

static F32Interval iv_abs(F32Interval a) {
    F32Interval r;
    if (a.lo >= 0.0f) {
        r.lo = a.lo;
        r.hi = a.hi;
    } else if (a.hi <= 0.0f) {
        r.lo = -a.hi;
        r.hi = -a.lo;
    } else {
        r.lo = 0.0f;
        r.hi = fmaxf(-a.lo, a.hi);
    }
    return r;
}

static F32Interval iv_neg(F32Interval a) {
    F32Interval r = { -a.hi, -a.lo };
    return r;
}

static F32Interval iv_min(F32Interval a, F32Interval b) {
    F32Interval r = { fminf(a.lo, b.lo), fminf(a.hi, b.hi) };
    return r;
}

static F32Interval iv_max(F32Interval a, F32Interval b) {
    F32Interval r = { fmaxf(a.lo, b.lo), fmaxf(a.hi, b.hi) };
    return r;
}

static F32Interval eval_tape_interval(const SceneView* view,
                                      const EshkolSceneNode* node,
                                      F32Interval ix,
                                      F32Interval iy) {
    F32Interval regs[ESHKOL_SCENE_MAX_TAPE_REGS];
    uint32_t len = node->payload_len;

    for (uint32_t i = 0; i < len; ++i) {
        EshkolSdfTapeOp op = read_tape_op(view, node->payload_offset + i);
        F32Interval res = iv_const(0.0f);

        switch (op.op) {
            case ESDF_OP_CONST:
                res = iv_const(op.imm_f32);
                break;
            case ESDF_OP_COORD_X:
                res = ix;
                break;
            case ESDF_OP_COORD_Y:
                res = iy;
                break;
            case ESDF_OP_PARAM:
                res = iv_const(read_param(view, node->param_base + (uint32_t)op.aux));
                break;
            case ESDF_OP_SQRT:
                res = iv_sqrt(regs[op.lhs_reg]);
                break;
            case ESDF_OP_ABS:
                res = iv_abs(regs[op.lhs_reg]);
                break;
            case ESDF_OP_NEG:
                res = iv_neg(regs[op.lhs_reg]);
                break;
            case ESDF_OP_ADD:
                res = iv_add(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_SUB:
                res = iv_sub(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_MUL:
                res = iv_mul(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_MIN:
                res = iv_min(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_MAX:
                res = iv_max(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_SMOOTH_MIN: {
                float k = (op.imm_f32 > 1e-6f) ? op.imm_f32 : 1e-6f;
                F32Interval m = iv_min(regs[op.lhs_reg], regs[op.rhs_reg]);
                res.lo = m.lo - 0.25f * k;
                res.hi = m.hi;
                break;
            }
            case ESDF_OP_CIRCLE_SDF: {
                F32Interval d2 = iv_add(iv_sq(regs[op.lhs_reg]), iv_sq(regs[op.rhs_reg]));
                res = iv_sub(iv_sqrt(d2), iv_const(op.imm_f32));
                break;
            }
            case ESDF_OP_BOX_SDF: {
                float hx = op.imm_f32;
                float hy = ((op.flags & ESDF_OP_FLAG_AUX_PARAM) != 0u)
                               ? read_param(view, node->param_base + (uint32_t)op.aux)
                               : hx;
                F32Interval qx = iv_sub(iv_abs(regs[op.lhs_reg]), iv_const(hx));
                F32Interval qy = iv_sub(iv_abs(regs[op.rhs_reg]), iv_const(hy));
                F32Interval zero = iv_const(0.0f);
                F32Interval ox = iv_max(qx, zero);
                F32Interval oy = iv_max(qy, zero);
                F32Interval outside = iv_sqrt(iv_add(iv_sq(ox), iv_sq(oy)));
                F32Interval inside = iv_min(iv_max(qx, qy), zero);
                res = iv_add(outside, inside);
                break;
            }
            default:
                res = iv_const(1.0f);
                break;
        }
        regs[i] = res;
    }

    return regs[len - 1u];
}

static float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static float eval_tape_scalar(const SceneView* view,
                              const EshkolSceneNode* node,
                              float px,
                              float py) {
    float regs[ESHKOL_SCENE_MAX_TAPE_REGS];
    uint32_t len = node->payload_len;

    for (uint32_t i = 0; i < len; ++i) {
        EshkolSdfTapeOp op = read_tape_op(view, node->payload_offset + i);
        float res = 0.0f;

        switch (op.op) {
            case ESDF_OP_CONST:
                res = op.imm_f32;
                break;
            case ESDF_OP_COORD_X:
                res = px;
                break;
            case ESDF_OP_COORD_Y:
                res = py;
                break;
            case ESDF_OP_PARAM:
                res = read_param(view, node->param_base + (uint32_t)op.aux);
                break;
            case ESDF_OP_SQRT:
                res = sqrtf(fmaxf(0.0f, regs[op.lhs_reg]));
                break;
            case ESDF_OP_ABS:
                res = fabsf(regs[op.lhs_reg]);
                break;
            case ESDF_OP_NEG:
                res = -regs[op.lhs_reg];
                break;
            case ESDF_OP_ADD:
                res = regs[op.lhs_reg] + regs[op.rhs_reg];
                break;
            case ESDF_OP_SUB:
                res = regs[op.lhs_reg] - regs[op.rhs_reg];
                break;
            case ESDF_OP_MUL:
                res = regs[op.lhs_reg] * regs[op.rhs_reg];
                break;
            case ESDF_OP_MIN:
                res = fminf(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_MAX:
                res = fmaxf(regs[op.lhs_reg], regs[op.rhs_reg]);
                break;
            case ESDF_OP_SMOOTH_MIN: {
                float a = regs[op.lhs_reg];
                float b = regs[op.rhs_reg];
                float k = (op.imm_f32 > 1e-6f) ? op.imm_f32 : 1e-6f;
                float h = clampf(0.5f + 0.5f * (b - a) / k, 0.0f, 1.0f);
                res = b * (1.0f - h) + a * h - k * h * (1.0f - h);
                break;
            }
            case ESDF_OP_CIRCLE_SDF: {
                float dx = regs[op.lhs_reg];
                float dy = regs[op.rhs_reg];
                res = sqrtf(dx * dx + dy * dy) - op.imm_f32;
                break;
            }
            case ESDF_OP_BOX_SDF: {
                float hx = op.imm_f32;
                float hy = ((op.flags & ESDF_OP_FLAG_AUX_PARAM) != 0u)
                               ? read_param(view, node->param_base + (uint32_t)op.aux)
                               : hx;
                float qx = fabsf(regs[op.lhs_reg]) - hx;
                float qy = fabsf(regs[op.rhs_reg]) - hy;
                float ox = fmaxf(qx, 0.0f);
                float oy = fmaxf(qy, 0.0f);
                res = sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0.0f);
                break;
            }
            default:
                res = 1.0f;
                break;
        }
        regs[i] = res;
    }

    return regs[len - 1u];
}

/* ── Clipping & Porter-Duff Blending Helpers ────────────────────────────── */

typedef struct clip_rect {
    float x0;
    float y0;
    float x1;
    float y1;
} ClipRect;

static ClipRect resolve_clip_rect(const SceneView* view,
                                  uint32_t clip_id,
                                  uint32_t viewport_w,
                                  uint32_t viewport_h) {
    ClipRect r = { 0.0f, 0.0f, (float)viewport_w, (float)viewport_h };
    uint32_t cur = clip_id;
    while (cur != 0u) {
        EshkolSceneNode cn = read_node(view, cur - 1u);
        float cx0 = cn.bounds[0];
        float cy0 = cn.bounds[1];
        float cx1 = cn.bounds[0] + cn.bounds[2];
        float cy1 = cn.bounds[1] + cn.bounds[3];
        if (cx0 > r.x0) r.x0 = cx0;
        if (cy0 > r.y0) r.y0 = cy0;
        if (cx1 < r.x1) r.x1 = cx1;
        if (cy1 < r.y1) r.y1 = cy1;
        cur = cn.clip_id;
    }
    return r;
}

static void blend_src_over(float dst[4], const float src_rgba[4], float cov) {
    float a = clampf(src_rgba[3] * cov, 0.0f, 1.0f);
    if (a <= 0.0f) {
        return;
    }
    float inv_a = 1.0f - a;
    dst[0] = clampf(src_rgba[0], 0.0f, 1.0f) * a + dst[0] * inv_a;
    dst[1] = clampf(src_rgba[1], 0.0f, 1.0f) * a + dst[1] * inv_a;
    dst[2] = clampf(src_rgba[2], 0.0f, 1.0f) * a + dst[2] * inv_a;
    dst[3] = a + dst[3] * inv_a;
}

static uint32_t rgba_to_xrgb8888(const float rgba[4]) {
    uint32_t r = (uint32_t)(clampf(rgba[0], 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t g = (uint32_t)(clampf(rgba[1], 0.0f, 1.0f) * 255.0f + 0.5f);
    uint32_t b = (uint32_t)(clampf(rgba[2], 0.0f, 1.0f) * 255.0f + 0.5f);
    return (r << 16) | (g << 8) | b;
}

/* ── Tier-3 Zero-PJRT C99/C11 CPU Tile Rasterizer ───────────────────────── */

int eshkol_scene_v1_rasterize_cpu(const void* scene_buf,
                                  size_t scene_bytes,
                                  uint32_t* xrgb8888_out,
                                  uint32_t stride_pixels,
                                  uint32_t clear_xrgb8888,
                                  EshkolSceneRasterStats* out_stats) {
    if (!xrgb8888_out) {
        return ESHKOL_SCENE_ERR_NULL;
    }

    int rc = eshkol_scene_v1_validate(scene_buf, scene_bytes, NULL);
    if (rc != ESHKOL_SCENE_OK) {
        return rc;
    }

    const uint8_t* base = (const uint8_t*)scene_buf;
    EshkolSceneHeader hdr = read_header(base);
    if (stride_pixels < hdr.viewport_w) {
        return ESHKOL_SCENE_ERR_BAD_VIEWPORT;
    }

    SceneView view;
    init_scene_view(base, &hdr, &view);

    EshkolSceneRasterStats stats;
    memset(&stats, 0, sizeof(stats));

    float clear_r = (float)((clear_xrgb8888 >> 16) & 0xFFu) / 255.0f;
    float clear_g = (float)((clear_xrgb8888 >> 8) & 0xFFu) / 255.0f;
    float clear_b = (float)(clear_xrgb8888 & 0xFFu) / 255.0f;

    uint32_t tiles_x = (hdr.viewport_w + ESHKOL_SCENE_TILE_SIZE - 1u) / ESHKOL_SCENE_TILE_SIZE;
    uint32_t tiles_y = (hdr.viewport_h + ESHKOL_SCENE_TILE_SIZE - 1u) / ESHKOL_SCENE_TILE_SIZE;
    stats.tiles_total = tiles_x * tiles_y;

    bool use_interval_prune = (hdr.flags & ESHKOL_SCENE_FLAG_INTERVAL_PRUNE) != 0u;

    /* L1-resident stack-allocated 16x16 RGBA tile buffer (4 KiB, zero malloc). */
    float tile_rgba[ESHKOL_SCENE_TILE_SIZE * ESHKOL_SCENE_TILE_SIZE][4];

    for (uint32_t ty = 0; ty < tiles_y; ++ty) {
        uint32_t y0 = ty * ESHKOL_SCENE_TILE_SIZE;
        uint32_t y1 = y0 + ESHKOL_SCENE_TILE_SIZE;
        if (y1 > hdr.viewport_h) y1 = hdr.viewport_h;

        for (uint32_t tx = 0; tx < tiles_x; ++tx) {
            uint32_t x0 = tx * ESHKOL_SCENE_TILE_SIZE;
            uint32_t x1 = x0 + ESHKOL_SCENE_TILE_SIZE;
            if (x1 > hdr.viewport_w) x1 = hdr.viewport_w;

            uint32_t tw = x1 - x0;
            uint32_t th = y1 - y0;

            for (uint32_t ly = 0; ly < th; ++ly) {
                for (uint32_t lx = 0; lx < tw; ++lx) {
                    uint32_t idx = ly * ESHKOL_SCENE_TILE_SIZE + lx;
                    tile_rgba[idx][0] = clear_r;
                    tile_rgba[idx][1] = clear_g;
                    tile_rgba[idx][2] = clear_b;
                    tile_rgba[idx][3] = 1.0f;
                }
            }

            for (uint32_t ni = 0; ni < hdr.node_count; ++ni) {
                EshkolSceneNode node = read_node(&view, ni);
                if (node.kind == ESCENE_CLIP_PUSH) {
                    continue;
                }

                ClipRect clip = resolve_clip_rect(&view, node.clip_id, hdr.viewport_w, hdr.viewport_h);
                if (clip.x1 <= clip.x0 || clip.y1 <= clip.y0) {
                    continue;
                }
                if (clip.x1 <= (float)x0 || clip.x0 >= (float)x1 ||
                    clip.y1 <= (float)y0 || clip.y0 >= (float)y1) {
                    continue;
                }

                if (node.kind == ESCENE_ROUNDED_QUAD) {
                    float bx = node.bounds[0];
                    float by = node.bounds[1];
                    float bw = node.bounds[2];
                    float bh = node.bounds[3];
                    if (bw <= 0.0f || bh <= 0.0f) {
                        continue;
                    }
                    if (bx + bw + 1.0f <= (float)x0 || bx - 1.0f >= (float)x1 ||
                        by + bh + 1.0f <= (float)y0 || by - 1.0f >= (float)y1) {
                        continue;
                    }

                    float hx = bw * 0.5f;
                    float hy = bh * 0.5f;
                    float cx = bx + hx;
                    float cy = by + hy;
                    float r = clampf(node.radii_border[0], 0.0f, fminf(hx, hy));
                    float border_w = fmaxf(0.0f, node.radii_border[1]);
                    bool border_only = (node.flags & ESCENE_NODE_FLAG_BORDER_ONLY) != 0u;

                    for (uint32_t py = y0; py < y1; ++py) {
                        float fy = (float)py + 0.5f;
                        if (fy < clip.y0 || fy >= clip.y1) continue;
                        for (uint32_t px = x0; px < x1; ++px) {
                            float fx = (float)px + 0.5f;
                            if (fx < clip.x0 || fx >= clip.x1) continue;

                            float qx = fabsf(fx - cx) - (hx - r);
                            float qy = fabsf(fy - cy) - (hy - r);
                            float ox = fmaxf(qx, 0.0f);
                            float oy = fmaxf(qy, 0.0f);
                            float sdf = sqrtf(ox * ox + oy * oy) + fminf(fmaxf(qx, qy), 0.0f) - r;

                            float outer_cov = clampf(0.5f - sdf, 0.0f, 1.0f);
                            float cov = outer_cov;
                            if (border_only && border_w > 0.0f) {
                                float inner_cov = clampf(0.5f - (sdf + border_w), 0.0f, 1.0f);
                                cov = clampf(outer_cov - inner_cov, 0.0f, 1.0f);
                            }

                            if (cov > 0.0f) {
                                uint32_t idx = (py - y0) * ESHKOL_SCENE_TILE_SIZE + (px - x0);
                                blend_src_over(tile_rgba[idx], node.color_rgba, cov);
                                stats.pixels_shaded++;
                            }
                        }
                    }
                } else if (node.kind == ESCENE_SDF2D_TAPE) {
                    if (use_interval_prune) {
                        F32Interval ix = { (float)x0 + 0.5f, (float)(x1 - 1u) + 0.5f };
                        F32Interval iy = { (float)y0 + 0.5f, (float)(y1 - 1u) + 0.5f };
                        F32Interval tile_sdf = eval_tape_interval(&view, &node, ix, iy);
                        if (tile_sdf.lo > 0.501f) {
                            stats.tiles_pruned_interval++;
                            continue;
                        }
                    }

                    stats.tiles_evaluated_fine++;
                    for (uint32_t py = y0; py < y1; ++py) {
                        float fy = (float)py + 0.5f;
                        if (fy < clip.y0 || fy >= clip.y1) continue;
                        for (uint32_t px = x0; px < x1; ++px) {
                            float fx = (float)px + 0.5f;
                            if (fx < clip.x0 || fx >= clip.x1) continue;

                            float sdf = eval_tape_scalar(&view, &node, fx, fy);
                            float cov = clampf(0.5f - sdf, 0.0f, 1.0f);
                            if (cov > 0.0f) {
                                uint32_t idx = (py - y0) * ESHKOL_SCENE_TILE_SIZE + (px - x0);
                                blend_src_over(tile_rgba[idx], node.color_rgba, cov);
                                stats.pixels_shaded++;
                            }
                        }
                    }
                } else if (node.kind == ESCENE_SPARSE_STRIP) {
                    for (uint32_t s = 0; s < node.payload_len; ++s) {
                        EshkolSparseStrip st = read_strip(&view, node.payload_offset + s);
                        uint32_t sx0 = (uint32_t)st.tile_x * 4u;
                        uint32_t sy0 = (uint32_t)st.tile_y * 4u;
                        uint32_t sx1 = sx0 + 4u;
                        uint32_t sy1 = sy0 + 4u;

                        if (sx1 <= x0 || sx0 >= x1 || sy1 <= y0 || sy0 >= y1) {
                            continue;
                        }

                        uint32_t rx0 = (sx0 > x0) ? sx0 : x0;
                        uint32_t ry0 = (sy0 > y0) ? sy0 : y0;
                        uint32_t rx1 = (sx1 < x1) ? sx1 : x1;
                        uint32_t ry1 = (sy1 < y1) ? sy1 : y1;

                        float strip_alpha = 1.0f;
                        if ((st.flags & ESHKOL_STRIP_FLAG_ALPHA8) != 0u) {
                            strip_alpha = (float)((st.coverage_mask >> 16) & 0xFFu) / 255.0f;
                        }

                        for (uint32_t py = ry0; py < ry1; ++py) {
                            float fy = (float)py + 0.5f;
                            if (fy < clip.y0 || fy >= clip.y1) continue;
                            uint32_t my = py - sy0;
                            for (uint32_t px = rx0; px < rx1; ++px) {
                                float fx = (float)px + 0.5f;
                                if (fx < clip.x0 || fx >= clip.x1) continue;
                                uint32_t mx = px - sx0;
                                uint32_t bit = my * 4u + mx;
                                if (((st.coverage_mask >> bit) & 1u) != 0u) {
                                    uint32_t idx = (py - y0) * ESHKOL_SCENE_TILE_SIZE + (px - x0);
                                    blend_src_over(tile_rgba[idx], node.color_rgba, strip_alpha);
                                    stats.pixels_shaded++;
                                }
                            }
                        }
                    }
                }
            }

            /* Flush tile RGBA -> XRGB8888 output framebuffer. */
            for (uint32_t ly = 0; ly < th; ++ly) {
                uint32_t* row = xrgb8888_out + (size_t)(y0 + ly) * (size_t)stride_pixels + x0;
                for (uint32_t lx = 0; lx < tw; ++lx) {
                    uint32_t idx = ly * ESHKOL_SCENE_TILE_SIZE + lx;
                    row[lx] = rgba_to_xrgb8888(tile_rgba[idx]);
                }
            }
        }
    }

    if (out_stats) {
        *out_stats = stats;
    }
    return ESHKOL_SCENE_OK;
}

/* ── Lock-Free SPSC Ring Buffer Helpers ─────────────────────────────────── */

int eshkol_scene_ring_init(EshkolSceneRing* ring,
                           EshkolSceneRingEntry* backing,
                           uint32_t capacity) {
    if (!ring || !backing) {
        return ESHKOL_SCENE_ERR_NULL;
    }
    if (capacity < 2u || (capacity & (capacity - 1u)) != 0u) {
        return ESHKOL_SCENE_ERR_MALFORMED;
    }
    ring->capacity = capacity;
    ring->mask = capacity - 1u;
    atomic_init(&ring->head, 0u);
    atomic_init(&ring->tail, 0u);
    ring->entries = backing;
    return ESHKOL_SCENE_OK;
}

bool eshkol_scene_ring_push(EshkolSceneRing* ring,
                            const EshkolSceneRingEntry* entry) {
    if (!ring || !ring->entries || !entry || ring->capacity < 2u) {
        return false;
    }
    uint32_t tail = atomic_load_explicit(&ring->tail, memory_order_relaxed);
    uint32_t head = atomic_load_explicit(&ring->head, memory_order_acquire);
    if ((uint32_t)(tail - head) >= ring->capacity) {
        return false;
    }
    ring->entries[tail & ring->mask] = *entry;
    atomic_store_explicit(&ring->tail, tail + 1u, memory_order_release);
    return true;
}

bool eshkol_scene_ring_pop(EshkolSceneRing* ring,
                           EshkolSceneRingEntry* out_entry) {
    if (!ring || !ring->entries || !out_entry || ring->capacity < 2u) {
        return false;
    }
    uint32_t head = atomic_load_explicit(&ring->head, memory_order_relaxed);
    uint32_t tail = atomic_load_explicit(&ring->tail, memory_order_acquire);
    if (head == tail) {
        return false;
    }
    *out_entry = ring->entries[head & ring->mask];
    atomic_store_explicit(&ring->head, head + 1u, memory_order_release);
    return true;
}

uint32_t eshkol_scene_ring_count(const EshkolSceneRing* ring) {
    if (!ring || !ring->entries) {
        return 0u;
    }
    uint32_t head = atomic_load_explicit((_Atomic uint32_t*)&ring->head, memory_order_acquire);
    uint32_t tail = atomic_load_explicit((_Atomic uint32_t*)&ring->tail, memory_order_acquire);
    return (uint32_t)(tail - head);
}
