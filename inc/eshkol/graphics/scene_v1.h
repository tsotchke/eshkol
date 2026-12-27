/**
 * @file scene_v1.h
 * @brief ADR-0070 Eshkol OS K5 Layer-0 Scene Graph ABI (eshkol_scene_v1) and
 *        Tier-3 Zero-PJRT C99/C11 CPU Tile Rasterizer interface.
 *
 * Pure C99/C11 & C++17 wire-format header with ZERO LLVM, MLIR, StableHLO,
 * PJRT, XLA, or GPU driver dependencies.
 *
 * All wire structs are little-endian, fixed-size, pointer-free (32-bit offsets
 * only), and zero-implicit-padding so they match 1:1 across C11, C++17, Eshkol
 * define-layout, WGSL, MSL 3.0, and SPIR-V 1.3.
 *
 * Wire buffer layout (packed, 8-byte aligned sections):
 *   [0]                   EshkolSceneHeader   (64 B)
 *   [+64]                 EshkolSceneNode     [node_count]    (80 B each)
 *   [+nodes]              EshkolSdfTapeOp     [tape_op_count] (16 B each)
 *   [+tape_ops]           EshkolSparseStrip   [strip_count]   (16 B each)
 *   [+strips]             EshkolSceneXform    [xform_count]   (24 B each)
 *   [+xforms]             float               [param_count]   ( 4 B each)
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */
#ifndef ESHKOL_GRAPHICS_SCENE_V1_H
#define ESHKOL_GRAPHICS_SCENE_V1_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
#include <atomic>
#define ESHKOL_SCENE_ATOMIC_U32 std::atomic<uint32_t>
#define ESHKOL_SCENE_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
#define ESHKOL_SCENE_ATOMIC_U32 _Atomic uint32_t
#define ESHKOL_SCENE_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define ESHKOL_SCENE_ATOMIC_U32 volatile uint32_t
#define ESHKOL_SCENE_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#else
#define ESHKOL_SCENE_ATOMIC_U32 volatile uint32_t
#define ESHKOL_SCENE_STATIC_ASSERT(cond, msg) \
    typedef char eshkol_scene_static_assert_##__LINE__[(cond) ? 1 : -1]
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ── Frozen ABI Constants ───────────────────────────────────────────────── */

/** Exact golden magic bytes {'E','S','C','1'} = 45 53 43 31 (endian-invariant). */
#define ESHKOL_SCENE_MAGIC_0 ((uint8_t)'E')
#define ESHKOL_SCENE_MAGIC_1 ((uint8_t)'S')
#define ESHKOL_SCENE_MAGIC_2 ((uint8_t)'C')
#define ESHKOL_SCENE_MAGIC_3 ((uint8_t)'1')

#define ESHKOL_SCENE_ABI_VERSION 1u

/** Header flags (EshkolSceneHeader.flags). */
#define ESHKOL_SCENE_FLAG_INTERVAL_PRUNE (1u << 0)
#define ESHKOL_SCENE_FLAG_AD_BACKWARD    (1u << 1)
#define ESHKOL_SCENE_FLAG_SF64_EXACT     (1u << 2)

/** Sentinel register index for unused SSA operands (0-operand / unary ops). */
#define ESHKOL_REG_NONE 0xFFFFu

/** Maximum SSA registers per SDF2D_TAPE node (stack-resident, zero malloc). */
#define ESHKOL_SCENE_MAX_TAPE_REGS 256u

/** Default maximum viewport dimension (matches ESHKOL_WINDOW_MAX_DIM). */
#define ESHKOL_SCENE_DEFAULT_MAX_DIM 16384u

/** Tile size in physical pixels for Tier-3 CPU tile rasterizer. */
#define ESHKOL_SCENE_TILE_SIZE 16u

/* ── Scene Node Kinds ───────────────────────────────────────────────────── */

typedef enum eshkol_scene_node_kind {
    ESCENE_ROUNDED_QUAD   = 1u,
    ESCENE_GLYPH_RUN      = 2u,
    ESCENE_SPARSE_STRIP   = 3u,
    ESCENE_SDF2D_TAPE     = 4u,
    ESCENE_SDF3D_RAYMARCH = 5u,
    ESCENE_SSE1_VOLUME    = 6u,
    ESCENE_CLIP_PUSH      = 7u,
    ESCENE_SURFACE_REF    = 8u
} EshkolSceneNodeKind;

/** Optional node flags (EshkolSceneNode.flags). */
#define ESCENE_NODE_FLAG_BORDER_ONLY (1u << 0)

/* ── SDF Tape Opcodes (Allowlisted SSA DAG Ops) ─────────────────────────── */

typedef enum eshkol_sdf_tape_opcode {
    /* 0-operand ops (valid at local_i == 0; lhs/rhs in {0, ESHKOL_REG_NONE}) */
    ESDF_OP_CONST      = 1u,  /* imm_f32 */
    ESDF_OP_COORD_X    = 2u,  /* pixel/tile X */
    ESDF_OP_COORD_Y    = 3u,  /* pixel/tile Y */
    ESDF_OP_PARAM      = 4u,  /* params[node.param_base + aux] */

    /* Unary ops (lhs_reg < local_i; rhs_reg in {0, ESHKOL_REG_NONE}) */
    ESDF_OP_SQRT       = 10u, /* sqrt(max(0, lhs)) */
    ESDF_OP_ABS        = 11u, /* |lhs| */
    ESDF_OP_NEG        = 12u, /* -lhs */

    /* Binary ops (lhs_reg < local_i && rhs_reg < local_i) */
    ESDF_OP_ADD        = 20u, /* lhs + rhs */
    ESDF_OP_SUB        = 21u, /* lhs - rhs */
    ESDF_OP_MUL        = 22u, /* lhs * rhs */
    ESDF_OP_MIN        = 23u, /* min(lhs, rhs) */
    ESDF_OP_MAX        = 24u, /* max(lhs, rhs) */
    ESDF_OP_SMOOTH_MIN = 25u, /* polynomial smooth min, k = imm_f32 */
    ESDF_OP_CIRCLE_SDF = 26u, /* sqrt(lhs^2 + rhs^2) - imm_f32 */
    ESDF_OP_BOX_SDF    = 27u  /* 2D box SDF(lhs, rhs; hx=imm_f32, hy=aux_param?param:imm_f32) */
} EshkolSdfTapeOpcode;

/** Tape op flags (EshkolSdfTapeOp.flags). */
#define ESDF_OP_FLAG_AUX_PARAM (1u << 0)

/** Sparse strip flags (EshkolSparseStrip.flags). */
#define ESHKOL_STRIP_FLAG_ALPHA8 (1u << 0) /* Uniform 8-bit alpha stored in coverage_mask[23:16] */

/* ── Frozen Wire Structs ────────────────────────────────────────────────── */

/** Exact 64-byte EshkolSceneHeader (little-endian wire format, zero implicit padding). */
typedef struct eshkol_scene_header {
    uint8_t  magic[4];       /* +0..+3   {'E','S','C','1'} = 45 53 43 31 */
    uint32_t abi_version;    /* +4..+7   ESHKOL_SCENE_ABI_VERSION (1u) */
    uint32_t viewport_w;     /* +8..+11  Viewport width in physical pixels */
    uint32_t viewport_h;     /* +12..+15 Viewport height in physical pixels */
    float    dpr;            /* +16..+19 IEEE-754 binary32 LE device pixel ratio */
    uint32_t flags;          /* +20..+23 ESHKOL_SCENE_FLAG_* bitmask */
    uint32_t node_count;     /* +24..+27 Number of EshkolSceneNode records */
    uint32_t tape_op_count;  /* +28..+31 Number of EshkolSdfTapeOp records */
    uint32_t strip_count;    /* +32..+35 Number of EshkolSparseStrip records */
    uint32_t xform_count;    /* +36..+39 Number of EshkolSceneXform records */
    uint32_t param_count;    /* +40..+43 Number of differentiable f32 parameter slots */
    uint32_t reserved0;      /* +44..+47 Explicit 4B alignment pad (MUST be 0) */
    uint64_t frame_epoch;    /* +48..+55 Monotonic non-zero 64-bit frame epoch */
    uint32_t reserved1[2];   /* +56..+63 Explicit 8B reserved padding (MUST be 0) */
} EshkolSceneHeader;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSceneHeader) == 64, "EshkolSceneHeader must be exactly 64 bytes");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, magic) == 0, "magic at +0");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, abi_version) == 4, "abi_version at +4");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, viewport_w) == 8, "viewport_w at +8");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, viewport_h) == 12, "viewport_h at +12");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, dpr) == 16, "dpr at +16");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, flags) == 20, "flags at +20");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, node_count) == 24, "node_count at +24");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, tape_op_count) == 28, "tape_op_count at +28");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, strip_count) == 32, "strip_count at +32");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, xform_count) == 36, "xform_count at +36");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, param_count) == 40, "param_count at +40");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, reserved0) == 44, "reserved0 at +44");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, frame_epoch) == 48, "frame_epoch at +48");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneHeader, reserved1) == 56, "reserved1 at +56");

/** Exact 80-byte EshkolSceneNode (zero implicit padding). */
typedef struct eshkol_scene_node {
    uint32_t kind;            /* +0..+3   EshkolSceneNodeKind */
    uint32_t clip_id;         /* +4..+7   0 = root/unclipped; k > 0 = prior CLIP_PUSH at index k - 1 */
    uint32_t xform_idx;       /* +8..+11  Transform index (0 if xform_count == 0, else < xform_count) */
    uint32_t surface_cap_id;  /* +12..+15 Privileged SurfaceCap ID (ESCENE_SURFACE_REF only) */
    float    bounds[4];       /* +16..+31 [x, y, w, h] in physical pixels */
    float    color_rgba[4];   /* +32..+47 [r, g, b, a] in [0.0f, 1.0f] */
    float    radii_border[4]; /* +48..+63 [corner_radius, border_width, aa_extra, reserved] */
    uint32_t payload_offset;  /* +64..+67 Start index in tape_ops / strips */
    uint32_t payload_len;     /* +68..+71 Element count in tape_ops / strips */
    uint32_t param_base;      /* +72..+75 Base index into params[] */
    uint32_t flags;           /* +76..+79 Node-specific flags */
} EshkolSceneNode;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSceneNode) == 80, "EshkolSceneNode must be exactly 80 bytes");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, kind) == 0, "kind at +0");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, clip_id) == 4, "clip_id at +4");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, xform_idx) == 8, "xform_idx at +8");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, surface_cap_id) == 12, "surface_cap_id at +12");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, bounds) == 16, "bounds at +16");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, color_rgba) == 32, "color_rgba at +32");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, radii_border) == 48, "radii_border at +48");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, payload_offset) == 64, "payload_offset at +64");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, payload_len) == 68, "payload_len at +68");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, param_base) == 72, "param_base at +72");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneNode, flags) == 76, "flags at +76");

/** Exact 16-byte EshkolSdfTapeOp (flat acyclic SSA DAG instruction). */
typedef struct eshkol_sdf_tape_op {
    uint16_t op;       /* +0..+1   EshkolSdfTapeOpcode */
    uint16_t flags;    /* +2..+3   ESDF_OP_FLAG_* */
    uint16_t dst_reg;  /* +4..+5   Destination SSA register (must equal local op index) */
    uint16_t lhs_reg;  /* +6..+7   LHS register (< dst_reg) or 0/ESHKOL_REG_NONE for 0-op */
    uint16_t rhs_reg;  /* +8..+9   RHS register (< dst_reg) or 0/ESHKOL_REG_NONE for 0-op/unary */
    uint16_t aux;      /* +10..+11 Parameter offset (PARAM / BOX_SDF AUX_PARAM) */
    float    imm_f32;  /* +12..+15 Immediate f32 constant / radius / k / half-extent */
} EshkolSdfTapeOp;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSdfTapeOp) == 16, "EshkolSdfTapeOp must be exactly 16 bytes");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, op) == 0, "op at +0");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, flags) == 2, "flags at +2");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, dst_reg) == 4, "dst_reg at +4");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, lhs_reg) == 6, "lhs_reg at +6");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, rhs_reg) == 8, "rhs_reg at +8");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, aux) == 10, "aux at +10");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSdfTapeOp, imm_f32) == 12, "imm_f32 at +12");

/** Exact 16-byte EshkolSparseStrip (Vello-style 4x4 coverage micro-tile). */
typedef struct eshkol_sparse_strip {
    uint16_t tile_x;        /* +0..+1   4x4 strip cell X (pixel_x / 4) */
    uint16_t tile_y;        /* +2..+3   4x4 strip cell Y (pixel_y / 4) */
    int16_t  winding_delta; /* +4..+5   Signed winding delta */
    uint16_t flags;         /* +6..+7   ESHKOL_STRIP_FLAG_* */
    uint32_t coverage_mask; /* +8..+11  Bits [15:0]: 4x4 pixel mask (ly*4+lx); [23:16]: optional alpha8 */
    uint32_t node_idx;      /* +12..+15 Owning EshkolSceneNode index (< node_count) */
} EshkolSparseStrip;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSparseStrip) == 16, "EshkolSparseStrip must be exactly 16 bytes");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, tile_x) == 0, "tile_x at +0");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, tile_y) == 2, "tile_y at +2");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, winding_delta) == 4, "winding_delta at +4");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, flags) == 6, "flags at +6");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, coverage_mask) == 8, "coverage_mask at +8");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSparseStrip, node_idx) == 12, "node_idx at +12");

/** Exact 24-byte 2D affine transform [a, b, tx, c, d, ty]. */
typedef struct eshkol_scene_xform {
    float m[6]; /* +0..+23 [a, b, tx, c, d, ty] */
} EshkolSceneXform;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSceneXform) == 24, "EshkolSceneXform must be exactly 24 bytes");

/* ── Lock-Free SPSC Streaming Ring Buffer (120 FPS Producer/Consumer) ───── */

/** Exact 32-byte SPSC ring entry for non-blocking frame/stream handoff. */
typedef struct eshkol_scene_ring_entry {
    uint64_t frame_epoch;    /* +0..+7   Monotonic 64-bit frame epoch */
    uint64_t gpu_fence_id;   /* +8..+15  Paired GPU/presentation fence ID */
    uint32_t buf_idx;        /* +16..+19 Double-buffer index (epoch & 1) */
    uint32_t byte_len;       /* +20..+23 Valid scene byte length */
    uint32_t surface_cap_id; /* +24..+27 Client K3 SurfaceCap ID */
    uint32_t flags;          /* +28..+31 Entry flags */
} EshkolSceneRingEntry;

ESHKOL_SCENE_STATIC_ASSERT(sizeof(EshkolSceneRingEntry) == 32, "EshkolSceneRingEntry must be exactly 32 bytes");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, frame_epoch) == 0, "frame_epoch at +0");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, gpu_fence_id) == 8, "gpu_fence_id at +8");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, buf_idx) == 16, "buf_idx at +16");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, byte_len) == 20, "byte_len at +20");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, surface_cap_id) == 24, "surface_cap_id at +24");
ESHKOL_SCENE_STATIC_ASSERT(offsetof(EshkolSceneRingEntry, flags) == 28, "flags at +28");

/**
 * Lock-free Single-Producer Single-Consumer (SPSC) ring buffer.
 * Zero heap allocation: caller supplies a power-of-2 backing array.
 * Decouples async network/qLLM streaming from the K5 render loop.
 */
typedef struct eshkol_scene_ring {
    uint32_t                capacity; /* Power of 2 (>= 2) */
    uint32_t                mask;     /* capacity - 1 */
    ESHKOL_SCENE_ATOMIC_U32 head;     /* Consumer index (acquire/release) */
    ESHKOL_SCENE_ATOMIC_U32 tail;     /* Producer index (acquire/release) */
    EshkolSceneRingEntry*   entries;  /* Caller-owned backing array[capacity] */
} EshkolSceneRing;

/* ── Status Codes, Validator, and Tier-3 CPU Rasterizer ─────────────────── */

typedef enum eshkol_scene_status {
    ESHKOL_SCENE_OK                    =  0,
    ESHKOL_SCENE_ERR_NULL              = -1,
    ESHKOL_SCENE_ERR_TRUNCATED         = -2,
    ESHKOL_SCENE_ERR_BAD_MAGIC         = -3,
    ESHKOL_SCENE_ERR_BAD_VERSION       = -4,
    ESHKOL_SCENE_ERR_NONZERO_RESERVED  = -5,
    ESHKOL_SCENE_ERR_BAD_EPOCH         = -6,
    ESHKOL_SCENE_ERR_BAD_VIEWPORT      = -7,
    ESHKOL_SCENE_ERR_OVERFLOW          = -8,
    ESHKOL_SCENE_ERR_BAD_NODE_KIND     = -9,
    ESHKOL_SCENE_ERR_BAD_CLIP          = -10,
    ESHKOL_SCENE_ERR_BAD_XFORM         = -11,
    ESHKOL_SCENE_ERR_BAD_PAYLOAD_BOUNDS = -12,
    ESHKOL_SCENE_ERR_BAD_TAPE_OP       = -13,
    ESHKOL_SCENE_ERR_BAD_TAPE_REG      = -14,
    ESHKOL_SCENE_ERR_BAD_PARAM_BOUNDS  = -15,
    ESHKOL_SCENE_ERR_BAD_STRIP         = -16,
    ESHKOL_SCENE_ERR_PRIVILEGED_NODE   = -17,
    ESHKOL_SCENE_ERR_MALFORMED         = -18
} EshkolSceneStatus;

typedef struct eshkol_scene_validate_opts {
    uint64_t last_frame_epoch;      /* 0 = no prior epoch; else requires frame_epoch > last_frame_epoch */
    uint32_t allow_privileged_refs; /* 0 = reject ESCENE_SURFACE_REF; 1 = allow Layer-0 privileged refs */
    uint32_t max_viewport_dim;      /* 0 = ESHKOL_SCENE_DEFAULT_MAX_DIM (16384u) */
} EshkolSceneValidateOpts;

typedef struct eshkol_scene_raster_stats {
    uint32_t tiles_total;           /* Total 16x16 tiles covering the viewport */
    uint32_t tiles_pruned_interval; /* SDF2D_TAPE tile evaluations pruned via [lo, hi] lo > 0.5 */
    uint32_t tiles_evaluated_fine;  /* SDF2D_TAPE tile evaluations that ran fine pixel shading */
    uint32_t pixels_shaded;         /* Pixels modified by non-zero coverage */
} EshkolSceneRasterStats;

/** Compute total packed byte size for a header (overflow-safe). */
int eshkol_scene_v1_required_bytes(const EshkolSceneHeader* hdr, size_t* out_bytes);

/**
 * O(N) fail-closed validator for an eshkol_scene_v1 wire buffer.
 * Validates magic {'E','S','C','1'}, ABI version, reserved zeros, viewport,
 * monotonic non-zero frame_epoch, overflow-safe section sizes, root-clip-safe
 * acyclic clip hierarchy, arity-aware acyclic SSA tape DAG, and strip/param/xform bounds.
 *
 * @param opts Optional validation options (may be NULL for untrusted defaults).
 * @return ESHKOL_SCENE_OK (0) on success, negative EshkolSceneStatus on error.
 */
int eshkol_scene_v1_validate(const void* scene_buf,
                             size_t scene_bytes,
                             const EshkolSceneValidateOpts* opts);

/**
 * Tier-3 Zero-PJRT deterministic C99/C11 CPU 16x16 tile rasterizer.
 * Validates scene_buf fail-closed before rasterizing into XRGB8888 (0x00RRGGBB).
 * Zero heap allocation.
 *
 * @param scene_buf      Packed eshkol_scene_v1 wire buffer.
 * @param scene_bytes    Size of scene_buf in bytes.
 * @param xrgb8888_out   Destination pixel buffer (0x00RRGGBB per pixel).
 * @param stride_pixels  Row stride in pixels (must be >= hdr->viewport_w).
 * @param clear_xrgb8888 Background clear color (0x00RRGGBB).
 * @param out_stats      Optional telemetry output (may be NULL).
 * @return ESHKOL_SCENE_OK (0) on success, negative EshkolSceneStatus on error.
 */
int eshkol_scene_v1_rasterize_cpu(const void* scene_buf,
                                  size_t scene_bytes,
                                  uint32_t* xrgb8888_out,
                                  uint32_t stride_pixels,
                                  uint32_t clear_xrgb8888,
                                  EshkolSceneRasterStats* out_stats);

/* ── Lock-Free SPSC Ring Helpers ────────────────────────────────────────── */

int      eshkol_scene_ring_init(EshkolSceneRing* ring,
                                EshkolSceneRingEntry* backing,
                                uint32_t capacity);
bool     eshkol_scene_ring_push(EshkolSceneRing* ring,
                                const EshkolSceneRingEntry* entry);
bool     eshkol_scene_ring_pop(EshkolSceneRing* ring,
                               EshkolSceneRingEntry* out_entry);
uint32_t eshkol_scene_ring_count(const EshkolSceneRing* ring);

#ifdef __cplusplus
}
#endif

#endif /* ESHKOL_GRAPHICS_SCENE_V1_H */
