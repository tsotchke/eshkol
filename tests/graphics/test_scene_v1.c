/**
 * @file test_scene_v1.c
 * @brief Unit tests for ADR-0070 Eshkol OS K5 Layer-0 Scene Graph ABI,
 *        fail-closed validator, Tier-3 Zero-PJRT CPU tile rasterizer,
 *        Fidget-style interval pruning, and lock-free SPSC ring buffer.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/graphics/scene_v1.h>

#include <math.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            return 1;                                                            \
        }                                                                        \
    } while (0)

static EshkolSceneHeader make_base_header(uint32_t w, uint32_t h, uint64_t epoch) {
    EshkolSceneHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic[0] = ESHKOL_SCENE_MAGIC_0;
    hdr.magic[1] = ESHKOL_SCENE_MAGIC_1;
    hdr.magic[2] = ESHKOL_SCENE_MAGIC_2;
    hdr.magic[3] = ESHKOL_SCENE_MAGIC_3;
    hdr.abi_version = ESHKOL_SCENE_ABI_VERSION;
    hdr.viewport_w = w;
    hdr.viewport_h = h;
    hdr.dpr = 1.0f;
    hdr.flags = ESHKOL_SCENE_FLAG_INTERVAL_PRUNE;
    hdr.frame_epoch = epoch;
    return hdr;
}

static uint32_t fnv1a_u32(const uint32_t* data, size_t count) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < count; ++i) {
        h ^= data[i];
        h *= 16777619u;
    }
    return h;
}

/* ── 1. ABI Layout & Golden Empty Frame Round-Trip ──────────────────────── */

static int test_empty_golden_frame(void) {
    EshkolSceneHeader hdr = make_base_header(32u, 32u, 1u);

    uint8_t wire[64];
    memcpy(wire, &hdr, sizeof(hdr));

    /* Golden endian-invariant magic bytes: 'E','S','C','1' = 45 53 43 31 */
    CHECK(wire[0] == 0x45u && wire[1] == 0x53u && wire[2] == 0x43u && wire[3] == 0x31u);

    size_t req = 0;
    CHECK(eshkol_scene_v1_required_bytes(&hdr, &req) == ESHKOL_SCENE_OK);
    CHECK(req == 64u);
    CHECK(eshkol_scene_v1_validate(wire, sizeof(wire), NULL) == ESHKOL_SCENE_OK);

    /* Unaligned buffer check (UBSan alignment safety) */
    uint8_t unaligned[65];
    unaligned[0] = 0xAAu;
    memcpy(unaligned + 1, wire, sizeof(wire));
    CHECK(eshkol_scene_v1_validate(unaligned + 1, sizeof(wire), NULL) == ESHKOL_SCENE_OK);

    /* Byte-identical round-trip */
    EshkolSceneHeader decoded;
    memcpy(&decoded, unaligned + 1, sizeof(decoded));
    CHECK(memcmp(&hdr, &decoded, sizeof(hdr)) == 0);

    /* Rasterize empty frame -> uniform clear color */
    uint32_t fb[32 * 32];
    EshkolSceneRasterStats stats;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire, sizeof(wire), fb, 32u, 0x00112233u, &stats) ==
          ESHKOL_SCENE_OK);
    CHECK(stats.tiles_total == 4u);
    CHECK(stats.pixels_shaded == 0u);
    for (size_t i = 0; i < 32u * 32u; ++i) {
        CHECK(fb[i] == 0x00112233u);
    }
    return 0;
}

/* ── 2. 1-Node / 1-Literal Golden Frame Round-Trip ──────────────────────── */

static int test_one_node_one_literal_golden_frame(void) {
    EshkolSceneHeader hdr = make_base_header(32u, 32u, 2u);
    hdr.node_count = 1u;
    hdr.tape_op_count = 1u;

    EshkolSceneNode node;
    memset(&node, 0, sizeof(node));
    node.kind = ESCENE_SDF2D_TAPE;
    node.clip_id = 0u; /* root-clip 0 valid even at node_idx == 0 */
    node.color_rgba[0] = 1.0f;
    node.color_rgba[1] = 0.5f;
    node.color_rgba[2] = 0.25f;
    node.color_rgba[3] = 1.0f;
    node.payload_offset = 0u;
    node.payload_len = 1u;

    EshkolSdfTapeOp op;
    memset(&op, 0, sizeof(op));
    op.op = ESDF_OP_CONST;
    op.dst_reg = 0u;
    op.lhs_reg = ESHKOL_REG_NONE;
    op.rhs_reg = ESHKOL_REG_NONE;
    op.imm_f32 = -1.0f; /* Everywhere inside SDF -> coverage = 1.0 */

    uint8_t wire[64 + 80 + 16];
    memcpy(wire, &hdr, 64);
    memcpy(wire + 64, &node, 80);
    memcpy(wire + 64 + 80, &op, 16);

    size_t req = 0;
    CHECK(eshkol_scene_v1_required_bytes(&hdr, &req) == ESHKOL_SCENE_OK);
    CHECK(req == sizeof(wire));

    EshkolSceneValidateOpts opts = { .last_frame_epoch = 1u, .allow_privileged_refs = 0u, .max_viewport_dim = 0u };
    CHECK(eshkol_scene_v1_validate(wire, sizeof(wire), &opts) == ESHKOL_SCENE_OK);

    /* Byte-identical round-trip */
    uint8_t wire_rt[sizeof(wire)];
    memcpy(wire_rt, wire, sizeof(wire));
    CHECK(memcmp(wire, wire_rt, sizeof(wire)) == 0);

    uint32_t fb[32 * 32];
    EshkolSceneRasterStats stats;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire_rt, sizeof(wire_rt), fb, 32u, 0x00000000u, &stats) ==
          ESHKOL_SCENE_OK);
    CHECK(stats.tiles_total == 4u);
    CHECK(stats.tiles_pruned_interval == 0u);
    CHECK(stats.tiles_evaluated_fine == 4u);
    CHECK(stats.pixels_shaded == 32u * 32u);

    /* (1.0, 0.5, 0.25) -> (255, 128, 64) = 0x00FF8040 */
    for (size_t i = 0; i < 32u * 32u; ++i) {
        CHECK(fb[i] == 0x00FF8040u);
    }
    return 0;
}

/* ── 3. Rounded Quad + Clip Push + Border-Only ──────────────────────────── */

static int test_rounded_quad_and_clip(void) {
    EshkolSceneHeader hdr = make_base_header(64u, 64u, 3u);
    hdr.node_count = 3u;

    /* Node 0: CLIP_PUSH [10, 10, 40, 40] */
    EshkolSceneNode clip;
    memset(&clip, 0, sizeof(clip));
    clip.kind = ESCENE_CLIP_PUSH;
    clip.clip_id = 0u;
    clip.bounds[0] = 10.0f;
    clip.bounds[1] = 10.0f;
    clip.bounds[2] = 40.0f;
    clip.bounds[3] = 40.0f;

    /* Node 1: ROUNDED_QUAD [4, 4, 56, 56], clipped by node 0 (clip_id = 1) */
    EshkolSceneNode quad;
    memset(&quad, 0, sizeof(quad));
    quad.kind = ESCENE_ROUNDED_QUAD;
    quad.clip_id = 1u;
    quad.bounds[0] = 4.0f;
    quad.bounds[1] = 4.0f;
    quad.bounds[2] = 56.0f;
    quad.bounds[3] = 56.0f;
    quad.color_rgba[0] = 0.0f;
    quad.color_rgba[1] = 1.0f;
    quad.color_rgba[2] = 0.0f;
    quad.color_rgba[3] = 1.0f;
    quad.radii_border[0] = 6.0f;

    /* Node 2: Border-only ROUNDED_QUAD [16, 16, 32, 32] */
    EshkolSceneNode border;
    memset(&border, 0, sizeof(border));
    border.kind = ESCENE_ROUNDED_QUAD;
    border.clip_id = 1u;
    border.bounds[0] = 16.0f;
    border.bounds[1] = 16.0f;
    border.bounds[2] = 32.0f;
    border.bounds[3] = 32.0f;
    border.color_rgba[0] = 1.0f;
    border.color_rgba[1] = 0.0f;
    border.color_rgba[2] = 0.0f;
    border.color_rgba[3] = 1.0f;
    border.radii_border[0] = 4.0f;
    border.radii_border[1] = 2.0f;
    border.flags = ESCENE_NODE_FLAG_BORDER_ONLY;

    uint8_t wire[64 + 3 * 80];
    memcpy(wire, &hdr, 64);
    memcpy(wire + 64, &clip, 80);
    memcpy(wire + 64 + 80, &quad, 80);
    memcpy(wire + 64 + 160, &border, 80);

    CHECK(eshkol_scene_v1_validate(wire, sizeof(wire), NULL) == ESHKOL_SCENE_OK);

    uint32_t fb[64 * 64];
    EshkolSceneRasterStats stats;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire, sizeof(wire), fb, 64u, 0x00000000u, &stats) ==
          ESHKOL_SCENE_OK);

    /* Outside clip (6, 6) must remain background black even though quad covers [4, 60) */
    CHECK(fb[6 * 64 + 6] == 0x00000000u);
    /* Inside clip & inside quad, outside border (12, 12) -> pure green */
    CHECK(fb[12 * 64 + 12] == 0x0000FF00u);
    /* On border edge (16, 32) -> pure red */
    CHECK(fb[32 * 64 + 16] == 0x00FF0000u);
    /* Deep inside border-only quad (32, 32) -> still green (interior untouched) */
    CHECK(fb[32 * 64 + 32] == 0x0000FF00u);

    return 0;
}

/* ── 4. SDF2D Tape + Fidget Interval Pruning Bit-Identity + Checksum ────── */

static int test_sdf2d_tape_interval_pruning_and_ops(void) {
    /* 128x128 viewport = 8x8 = 64 tiles.
     * Tape evaluates smooth_min(circle(24,24,r=8), box(36,24,hx=6,hy=param[0]=5), k=3.0)
     * using COORD_X, COORD_Y, CONST, PARAM, SUB, CIRCLE_SDF, BOX_SDF, SMOOTH_MIN. */
    EshkolSceneHeader hdr = make_base_header(128u, 128u, 4u);
    hdr.node_count = 1u;
    hdr.tape_op_count = 11u;
    hdr.param_count = 2u; /* param[0] = 5.0 (hy), param[1] = 24.0 (cy) */

    EshkolSceneNode node;
    memset(&node, 0, sizeof(node));
    node.kind = ESCENE_SDF2D_TAPE;
    node.clip_id = 0u;
    node.color_rgba[0] = 0.2f;
    node.color_rgba[1] = 0.6f;
    node.color_rgba[2] = 1.0f;
    node.color_rgba[3] = 1.0f;
    node.payload_offset = 0u;
    node.payload_len = 11u;
    node.param_base = 0u;

    EshkolSdfTapeOp ops[11];
    memset(ops, 0, sizeof(ops));
    /* r0 = x */
    ops[0] = (EshkolSdfTapeOp){ ESDF_OP_COORD_X, 0, 0, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 0, 0.0f };
    /* r1 = y */
    ops[1] = (EshkolSdfTapeOp){ ESDF_OP_COORD_Y, 0, 1, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 0, 0.0f };
    /* r2 = 24.0 */
    ops[2] = (EshkolSdfTapeOp){ ESDF_OP_CONST, 0, 2, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 0, 24.0f };
    /* r3 = param[1] = 24.0 */
    ops[3] = (EshkolSdfTapeOp){ ESDF_OP_PARAM, 0, 3, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 1, 0.0f };
    /* r4 = x - 24 */
    ops[4] = (EshkolSdfTapeOp){ ESDF_OP_SUB, 0, 4, 0, 2, 0, 0.0f };
    /* r5 = y - 24 */
    ops[5] = (EshkolSdfTapeOp){ ESDF_OP_SUB, 0, 5, 1, 3, 0, 0.0f };
    /* r6 = circle_sdf(r4, r5, r=8.0) */
    ops[6] = (EshkolSdfTapeOp){ ESDF_OP_CIRCLE_SDF, 0, 6, 4, 5, 0, 8.0f };
    /* r7 = 36.0 */
    ops[7] = (EshkolSdfTapeOp){ ESDF_OP_CONST, 0, 7, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 0, 36.0f };
    /* r8 = x - 36 */
    ops[8] = (EshkolSdfTapeOp){ ESDF_OP_SUB, 0, 8, 0, 7, 0, 0.0f };
    /* r9 = box_sdf(r8, r5, hx=6.0, hy=param[0]=5.0) */
    ops[9] = (EshkolSdfTapeOp){ ESDF_OP_BOX_SDF, ESDF_OP_FLAG_AUX_PARAM, 9, 8, 5, 0, 6.0f };
    /* r10 = smooth_min(r6, r9, k=3.0) */
    ops[10] = (EshkolSdfTapeOp){ ESDF_OP_SMOOTH_MIN, 0, 10, 6, 9, 0, 3.0f };

    float params[2] = { 5.0f, 24.0f };

    size_t wire_size = 64 + 80 + 11 * 16 + 2 * 4;
    uint8_t* wire = (uint8_t*)malloc(wire_size);
    CHECK(wire != NULL);
    memcpy(wire, &hdr, 64);
    memcpy(wire + 64, &node, 80);
    memcpy(wire + 64 + 80, ops, sizeof(ops));
    memcpy(wire + 64 + 80 + sizeof(ops), params, sizeof(params));

    CHECK(eshkol_scene_v1_validate(wire, wire_size, NULL) == ESHKOL_SCENE_OK);

    uint32_t* fb_pruned = (uint32_t*)malloc(128u * 128u * sizeof(uint32_t));
    uint32_t* fb_unpruned = (uint32_t*)malloc(128u * 128u * sizeof(uint32_t));
    CHECK(fb_pruned != NULL && fb_unpruned != NULL);

    EshkolSceneRasterStats stats_pruned;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire, wire_size, fb_pruned, 128u, 0x00101010u, &stats_pruned) ==
          ESHKOL_SCENE_OK);

    /* Verify significant Fidget-style interval pruning occurred (> 45 of 64 tiles skipped!) */
    CHECK(stats_pruned.tiles_total == 64u);
    CHECK(stats_pruned.tiles_pruned_interval >= 45u);
    CHECK(stats_pruned.tiles_pruned_interval + stats_pruned.tiles_evaluated_fine == 64u);

    /* Re-run with interval pruning DISABLED and verify 100% bit-identical framebuffer! */
    hdr.flags &= ~ESHKOL_SCENE_FLAG_INTERVAL_PRUNE;
    memcpy(wire, &hdr, 64);
    EshkolSceneRasterStats stats_unpruned;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire, wire_size, fb_unpruned, 128u, 0x00101010u, &stats_unpruned) ==
          ESHKOL_SCENE_OK);
    CHECK(stats_unpruned.tiles_pruned_interval == 0u);
    CHECK(stats_unpruned.tiles_evaluated_fine == 64u);

    CHECK(memcmp(fb_pruned, fb_unpruned, 128u * 128u * sizeof(uint32_t)) == 0);
    CHECK(fnv1a_u32(fb_pruned, 128u * 128u) == fnv1a_u32(fb_unpruned, 128u * 128u));

    /* Center of circle (24, 24) and box (36, 24) must be shaded; far corner (120, 120) must be clear */
    CHECK(fb_pruned[24 * 128 + 24] != 0x00101010u);
    CHECK(fb_pruned[24 * 128 + 36] != 0x00101010u);
    CHECK(fb_pruned[120 * 128 + 120] == 0x00101010u);

    free(fb_pruned);
    free(fb_unpruned);
    free(wire);
    return 0;
}

/* ── 5. Sparse Strip (4x4 Coverage Mask) ────────────────────────────────── */

static int test_sparse_strip(void) {
    EshkolSceneHeader hdr = make_base_header(32u, 32u, 5u);
    hdr.node_count = 1u;
    hdr.strip_count = 2u;

    EshkolSceneNode node;
    memset(&node, 0, sizeof(node));
    node.kind = ESCENE_SPARSE_STRIP;
    node.clip_id = 0u;
    node.color_rgba[0] = 1.0f;
    node.color_rgba[1] = 1.0f;
    node.color_rgba[2] = 0.0f;
    node.color_rgba[3] = 1.0f;
    node.payload_offset = 0u;
    node.payload_len = 2u;

    /* Strip 0: tile (1, 1) -> pixels [4..7, 4..7], checkerboard mask 0xA5A5 */
    EshkolSparseStrip strips[2];
    memset(strips, 0, sizeof(strips));
    strips[0].tile_x = 1u;
    strips[0].tile_y = 1u;
    strips[0].winding_delta = 1;
    strips[0].coverage_mask = 0x0000A5A5u;
    strips[0].node_idx = 0u;

    /* Strip 1: tile (2, 1) -> pixels [8..11, 4..7], full 4x4 with 50% alpha8 */
    strips[1].tile_x = 2u;
    strips[1].tile_y = 1u;
    strips[1].winding_delta = 1;
    strips[1].flags = ESHKOL_STRIP_FLAG_ALPHA8;
    strips[1].coverage_mask = (0x80u << 16) | 0xFFFFu;
    strips[1].node_idx = 0u;

    uint8_t wire[64 + 80 + 2 * 16];
    memcpy(wire, &hdr, 64);
    memcpy(wire + 64, &node, 80);
    memcpy(wire + 64 + 80, strips, sizeof(strips));

    CHECK(eshkol_scene_v1_validate(wire, sizeof(wire), NULL) == ESHKOL_SCENE_OK);

    uint32_t fb[32 * 32];
    EshkolSceneRasterStats stats;
    CHECK(eshkol_scene_v1_rasterize_cpu(wire, sizeof(wire), fb, 32u, 0x00000000u, &stats) ==
          ESHKOL_SCENE_OK);

    /* Strip 0 has 8 set bits in 0xA5A5; Strip 1 has 16 set bits -> 24 pixels shaded */
    CHECK(stats.pixels_shaded == 24u);
    /* Bit 0 (lx=0,ly=0) of 0xA5A5 is 1 -> pixel (4, 4) is pure yellow 0x00FFFF00 */
    CHECK(fb[4 * 32 + 4] == 0x00FFFF00u);
    /* Bit 1 (lx=1,ly=0) of 0xA5A5 is 0 -> pixel (5, 4) is black */
    CHECK(fb[4 * 32 + 5] == 0x00000000u);
    /* Strip 1 pixel (8, 4) is ~50% yellow (0x80 / 0xFF * 255 = 128 = 0x80) */
    CHECK(fb[4 * 32 + 8] == 0x00808000u);

    uint32_t cksum = fnv1a_u32(fb, 32u * 32u);
    CHECK(cksum != 0u);
    return 0;
}

/* ── 6. Negative Fail-Closed Validation Tests ───────────────────────────── */

static int test_negative_validation(void) {
    CHECK(eshkol_scene_v1_validate(NULL, 64, NULL) == ESHKOL_SCENE_ERR_NULL);

    EshkolSceneHeader hdr = make_base_header(32u, 32u, 10u);
    CHECK(eshkol_scene_v1_validate(&hdr, 63, NULL) == ESHKOL_SCENE_ERR_TRUNCATED);

    /* Bad magic */
    EshkolSceneHeader bad = hdr;
    bad.magic[3] = '2';
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_BAD_MAGIC);

    /* Bad ABI version */
    bad = hdr;
    bad.abi_version = 2u;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_BAD_VERSION);

    /* Nonzero reserved0 / reserved1 */
    bad = hdr;
    bad.reserved0 = 1u;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_NONZERO_RESERVED);
    bad = hdr;
    bad.reserved1[1] = 1u;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_NONZERO_RESERVED);

    /* Zero epoch and non-monotonic epoch */
    bad = hdr;
    bad.frame_epoch = 0u;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_BAD_EPOCH);
    EshkolSceneValidateOpts mono_opts = { .last_frame_epoch = 10u, .allow_privileged_refs = 0u, .max_viewport_dim = 0u };
    CHECK(eshkol_scene_v1_validate(&hdr, sizeof(hdr), &mono_opts) == ESHKOL_SCENE_ERR_BAD_EPOCH);

    /* Bad viewport */
    bad = hdr;
    bad.viewport_w = 0u;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_BAD_VIEWPORT);
    bad = hdr;
    bad.dpr = NAN;
    CHECK(eshkol_scene_v1_validate(&bad, sizeof(bad), NULL) == ESHKOL_SCENE_ERR_BAD_VIEWPORT);

    /* Privileged ESCENE_SURFACE_REF rejected by default, allowed when opted-in */
    {
        EshkolSceneHeader sh = make_base_header(32u, 32u, 11u);
        sh.node_count = 1u;
        EshkolSceneNode sn;
        memset(&sn, 0, sizeof(sn));
        sn.kind = ESCENE_SURFACE_REF;
        uint8_t buf[64 + 80];
        memcpy(buf, &sh, 64);
        memcpy(buf + 64, &sn, 80);
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), NULL) == ESHKOL_SCENE_ERR_PRIVILEGED_NODE);
        EshkolSceneValidateOpts priv = { .last_frame_epoch = 0u, .allow_privileged_refs = 1u, .max_viewport_dim = 0u };
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), &priv) == ESHKOL_SCENE_OK);
    }

    /* Cyclic / self-referential clip_id (node 0 referencing clip_id = 1) */
    {
        EshkolSceneHeader sh = make_base_header(32u, 32u, 12u);
        sh.node_count = 1u;
        EshkolSceneNode sn;
        memset(&sn, 0, sizeof(sn));
        sn.kind = ESCENE_CLIP_PUSH;
        sn.clip_id = 1u; /* self-cycle! */
        uint8_t buf[64 + 80];
        memcpy(buf, &sh, 64);
        memcpy(buf + 64, &sn, 80);
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), NULL) == ESHKOL_SCENE_ERR_BAD_CLIP);
    }

    /* Clip referencing non-CLIP_PUSH node */
    {
        EshkolSceneHeader sh = make_base_header(32u, 32u, 13u);
        sh.node_count = 2u;
        EshkolSceneNode nodes[2];
        memset(nodes, 0, sizeof(nodes));
        nodes[0].kind = ESCENE_ROUNDED_QUAD;
        nodes[1].kind = ESCENE_ROUNDED_QUAD;
        nodes[1].clip_id = 1u; /* node 0 is NOT CLIP_PUSH */
        uint8_t buf[64 + 2 * 80];
        memcpy(buf, &sh, 64);
        memcpy(buf + 64, nodes, sizeof(nodes));
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), NULL) == ESHKOL_SCENE_ERR_BAD_CLIP);
    }

    /* Invalid tape register ref (forward ref & self-cycle) and out-of-bounds param */
    {
        EshkolSceneHeader sh = make_base_header(32u, 32u, 14u);
        sh.node_count = 1u;
        sh.tape_op_count = 1u;
        EshkolSceneNode sn;
        memset(&sn, 0, sizeof(sn));
        sn.kind = ESCENE_SDF2D_TAPE;
        sn.payload_offset = 0u;
        sn.payload_len = 1u;
        EshkolSdfTapeOp op = { ESDF_OP_ADD, 0, 0, 0, 0, 0, 0.0f }; /* lhs_reg == dst_reg == 0 cycle! */
        uint8_t buf[64 + 80 + 16];
        memcpy(buf, &sh, 64);
        memcpy(buf + 64, &sn, 80);
        memcpy(buf + 64 + 80, &op, 16);
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), NULL) == ESHKOL_SCENE_ERR_BAD_TAPE_REG);

        /* Out-of-bounds param */
        op = (EshkolSdfTapeOp){ ESDF_OP_PARAM, 0, 0, ESHKOL_REG_NONE, ESHKOL_REG_NONE, 0, 0.0f };
        memcpy(buf + 64 + 80, &op, 16);
        CHECK(eshkol_scene_v1_validate(buf, sizeof(buf), NULL) == ESHKOL_SCENE_ERR_BAD_PARAM_BOUNDS);
    }

    return 0;
}

/* ── 7. Lock-Free SPSC Ring Buffer (Single-Thread + Multi-Thread Stress) ── */

typedef struct spsc_ctx {
    EshkolSceneRing* ring;
    uint32_t         count;
    int              failed;
} SpscCtx;

static void* spsc_producer(void* arg) {
    SpscCtx* ctx = (SpscCtx*)arg;
    for (uint32_t i = 1u; i <= ctx->count; ++i) {
        EshkolSceneRingEntry e;
        e.frame_epoch = (uint64_t)i;
        e.gpu_fence_id = (uint64_t)i * 10u;
        e.buf_idx = i & 1u;
        e.byte_len = 64u + i;
        e.surface_cap_id = 7u;
        e.flags = 0u;
        while (!eshkol_scene_ring_push(ctx->ring, &e)) {
            /* spin until consumer drains */
        }
    }
    return NULL;
}

static int test_spsc_ring(void) {
    EshkolSceneRing ring;
    EshkolSceneRingEntry backing[8];

    /* Invalid capacities rejected */
    CHECK(eshkol_scene_ring_init(&ring, backing, 0u) != ESHKOL_SCENE_OK);
    CHECK(eshkol_scene_ring_init(&ring, backing, 1u) != ESHKOL_SCENE_OK);
    CHECK(eshkol_scene_ring_init(&ring, backing, 3u) != ESHKOL_SCENE_OK);
    CHECK(eshkol_scene_ring_init(&ring, backing, 8u) == ESHKOL_SCENE_OK);

    /* Fill to full capacity (8), verify 9th fails, pop all in FIFO order */
    for (uint32_t i = 1u; i <= 8u; ++i) {
        EshkolSceneRingEntry e = { i, i + 100u, i & 1u, 64u, 1u, 0u };
        CHECK(eshkol_scene_ring_push(&ring, &e));
    }
    CHECK(eshkol_scene_ring_count(&ring) == 8u);
    {
        EshkolSceneRingEntry extra = { 9u, 109u, 1u, 64u, 1u, 0u };
        CHECK(!eshkol_scene_ring_push(&ring, &extra));
    }
    for (uint32_t i = 1u; i <= 8u; ++i) {
        EshkolSceneRingEntry out;
        CHECK(eshkol_scene_ring_pop(&ring, &out));
        CHECK(out.frame_epoch == (uint64_t)i);
        CHECK(out.gpu_fence_id == (uint64_t)(i + 100u));
        CHECK(out.buf_idx == (i & 1u));
    }
    CHECK(eshkol_scene_ring_count(&ring) == 0u);
    {
        EshkolSceneRingEntry empty_out;
        CHECK(!eshkol_scene_ring_pop(&ring, &empty_out));
    }

    /* Multi-threaded producer/consumer stress test (50,000 frames) */
    EshkolSceneRingEntry mt_backing[64];
    CHECK(eshkol_scene_ring_init(&ring, mt_backing, 64u) == ESHKOL_SCENE_OK);

    SpscCtx ctx = { .ring = &ring, .count = 50000u, .failed = 0 };
    pthread_t prod;
    CHECK(pthread_create(&prod, NULL, spsc_producer, &ctx) == 0);

    uint64_t last_epoch = 0u;
    for (uint32_t i = 1u; i <= ctx.count; ++i) {
        EshkolSceneRingEntry out;
        while (!eshkol_scene_ring_pop(&ring, &out)) {
            /* spin */
        }
        CHECK(out.frame_epoch == (uint64_t)i);
        CHECK(out.frame_epoch > last_epoch);
        CHECK(out.gpu_fence_id == (uint64_t)i * 10u);
        CHECK(out.buf_idx == (i & 1u));
        CHECK(out.byte_len == 64u + i);
        last_epoch = out.frame_epoch;
    }

    CHECK(pthread_join(prod, NULL) == 0);
    CHECK(eshkol_scene_ring_count(&ring) == 0u);
    return 0;
}

int main(void) {
    if (test_empty_golden_frame() != 0) return 1;
    if (test_one_node_one_literal_golden_frame() != 0) return 1;
    if (test_rounded_quad_and_clip() != 0) return 1;
    if (test_sdf2d_tape_interval_pruning_and_ops() != 0) return 1;
    if (test_sparse_strip() != 0) return 1;
    if (test_negative_validation() != 0) return 1;
    if (test_spsc_ring() != 0) return 1;

    printf("ALL scene_v1_unit TESTS PASSED\n");
    return 0;
}
