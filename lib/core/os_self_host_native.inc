/*
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 *
 * Eshkol OS Phase U6: Freestanding native machine code & standalone W^X
 * ELF64 emitter for x86_64, AArch64, and RISC-V 64.
 */

#include "os_self_host_internal.h"

/* ── Native Machine Code & Standalone W^X ELF64 Emitter ── */

typedef enum sh_patch_kind {
    SH_PATCH_CALL_FUNC = 1,
    SH_PATCH_JUMP      = 2,
    SH_PATCH_JZ        = 3
} sh_patch_kind_t;

typedef struct sh_native_patch {
    uint32_t kind;
    uint32_t offset;
    uint32_t target;
    uint32_t reserved;
} sh_native_patch_t;

typedef struct sh_native_ctx {
    sh_prog_t* prog;
    eshkol_os_target_isa_t target;
    uint8_t* text;
    uint32_t text_len;
    uint32_t text_cap;
    sh_native_patch_t* patches;
    uint32_t n_patches;
    uint32_t func_offsets[SH_MAX_FUNCS];
    sh_local_var_t locals[SH_MAX_LOCALS];
    uint32_t n_locals;
    uint32_t n_params;
    uint32_t let_depth;
    uint32_t instr_count;
} sh_native_ctx_t;

static int sh_nat_u8(sh_native_ctx_t* nc, uint8_t b) {
    if (nc->text_len >= nc->text_cap) return -1;
    nc->text[nc->text_len++] = b;
    return 0;
}

static int sh_nat_u32(sh_native_ctx_t* nc, uint32_t w) {
    if (nc->text_len + 4u > nc->text_cap) return -1;
    sh_put_u32_le(nc->text + nc->text_len, w);
    nc->text_len += 4u;
    nc->instr_count++;
    return 0;
}

static int sh_nat_u64(sh_native_ctx_t* nc, uint64_t q) {
    if (nc->text_len + 8u > nc->text_cap) return -1;
    sh_put_u64_le(nc->text + nc->text_len, q);
    nc->text_len += 8u;
    return 0;
}

static int sh_nat_bytes(sh_native_ctx_t* nc, const uint8_t* src, uint32_t n) {
    if (nc->text_len + n > nc->text_cap) return -1;
    sh_copy(nc->text + nc->text_len, src, n);
    nc->text_len += n;
    nc->instr_count++;
    return 0;
}

static int sh_nat_add_patch(sh_native_ctx_t* nc, sh_patch_kind_t kind, uint32_t off, uint32_t target) {
    if (nc->n_patches >= SH_MAX_NATIVE_PATCHES) return -1;
    uint32_t idx = nc->n_patches++;
    nc->patches[idx].kind = (uint32_t)kind;
    nc->patches[idx].offset = off;
    nc->patches[idx].target = target;
    nc->patches[idx].reserved = 0u;
    return 0;
}

/* ── RISC-V 64 Instruction Encoders ── */

static uint32_t rv_r(uint32_t f7, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return ((f7 & 0x7Fu) << 25) | ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) |
           ((f3 & 0x7u) << 12) | ((rd & 0x1Fu) << 7) | (op & 0x7Fu);
}

static uint32_t rv_i(int32_t imm, uint32_t rs1, uint32_t f3, uint32_t rd, uint32_t op) {
    return (((uint32_t)imm & 0xFFFu) << 20) | ((rs1 & 0x1Fu) << 15) |
           ((f3 & 0x7u) << 12) | ((rd & 0x1Fu) << 7) | (op & 0x7Fu);
}

static uint32_t rv_s(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3, uint32_t op) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 5) & 0x7Fu) << 25) | ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) |
           ((f3 & 0x7u) << 12) | ((u & 0x1Fu) << 7) | (op & 0x7Fu);
}

static uint32_t rv_b(int32_t imm, uint32_t rs2, uint32_t rs1, uint32_t f3) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 12) & 1u) << 31) | (((u >> 5) & 0x3Fu) << 25) |
           ((rs2 & 0x1Fu) << 20) | ((rs1 & 0x1Fu) << 15) | ((f3 & 0x7u) << 12) |
           (((u >> 1) & 0xFu) << 8) | (((u >> 11) & 1u) << 7) | 0x63u;
}

static uint32_t rv_j(int32_t imm, uint32_t rd) {
    uint32_t u = (uint32_t)imm;
    return (((u >> 20) & 1u) << 31) | (((u >> 1) & 0x3FFu) << 21) |
           (((u >> 11) & 1u) << 20) | (((u >> 12) & 0xFFu) << 12) |
           ((rd & 0x1Fu) << 7) | 0x6Fu;
}

/* ── ISA-Unified Macro-Operations (x86_64, AArch64, RISC-V 64) ── */

static int sh_nat_load_imm_reg(sh_native_ctx_t* nc, uint32_t reg, int64_t val) {
    uint64_t u = (uint64_t)val;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        /* movabs r64, imm64 (supports rax=0, rdi=7, rsi=6, rdx=2, rcx=1, r8=8..r10=10) */
        uint8_t rex = (reg >= 8u) ? 0x49u : 0x48u;
        uint8_t op = (uint8_t)(0xB8u + (reg & 7u));
        if (sh_nat_u8(nc, rex) < 0 || sh_nat_u8(nc, op) < 0 || sh_nat_u64(nc, u) < 0) return -1;
        nc->instr_count++;
        return 0;
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        uint32_t w0 = (uint32_t)(u & 0xFFFFu);
        uint32_t w1 = (uint32_t)((u >> 16) & 0xFFFFu);
        uint32_t w2 = (uint32_t)((u >> 32) & 0xFFFFu);
        uint32_t w3 = (uint32_t)((u >> 48) & 0xFFFFu);
        if (sh_nat_u32(nc, 0xD2800000u | (w0 << 5) | (reg & 31u)) < 0) return -1;
        if (w1 != 0u && sh_nat_u32(nc, 0xF2A00000u | (w1 << 5) | (reg & 31u)) < 0) return -1;
        if (w2 != 0u && sh_nat_u32(nc, 0xF2C00000u | (w2 << 5) | (reg & 31u)) < 0) return -1;
        if (w3 != 0u && sh_nat_u32(nc, 0xF2E00000u | (w3 << 5) | (reg & 31u)) < 0) return -1;
        return 0;
    } else {
        /* RISC-V 64: 1 instruction for [-2048, 2047], else top-9 + 5x11-bit shifts */
        if (val >= -2048 && val <= 2047) {
            return sh_nat_u32(nc, rv_i((int32_t)val, 0u, 0u, reg, 0x13u));
        }
        int32_t top9 = (int32_t)(val >> 55);
        if (sh_nat_u32(nc, rv_i(top9, 0u, 0u, reg, 0x13u)) < 0) return -1;
        for (int shift = 44; shift >= 0; shift -= 11) {
            uint32_t chunk = (uint32_t)((u >> (unsigned)shift) & 0x7FFu);
            if (sh_nat_u32(nc, rv_i(11, reg, 1u, reg, 0x13u)) < 0) return -1; /* slli reg, reg, 11 */
            if (chunk != 0u) {
                if (sh_nat_u32(nc, rv_i((int32_t)chunk, reg, 6u, reg, 0x13u)) < 0) return -1; /* ori */
            }
        }
        return 0;
    }
}

static int sh_nat_push_acc(sh_native_ctx_t* nc) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t b[1] = {0x50u}; /* push rax */
        return sh_nat_bytes(nc, b, 1u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        return sh_nat_u32(nc, 0xF81F0FE0u); /* str x0, [sp, #-16]! */
    } else {
        if (sh_nat_u32(nc, rv_i(-8, 2u, 0u, 2u, 0x13u)) < 0) return -1; /* addi sp, sp, -8 */
        return sh_nat_u32(nc, rv_s(0, 10u, 2u, 3u, 0x23u));             /* sd a0, 0(sp) */
    }
}

static int sh_nat_pop_reg(sh_native_ctx_t* nc, uint32_t reg) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        if (reg >= 8u) {
            uint8_t b[2] = {0x41u, (uint8_t)(0x58u + (reg & 7u))};
            return sh_nat_bytes(nc, b, 2u);
        } else {
            uint8_t b[1] = {(uint8_t)(0x58u + (reg & 7u))};
            return sh_nat_bytes(nc, b, 1u);
        }
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        return sh_nat_u32(nc, 0xF84107E0u | (reg & 31u)); /* ldr xN, [sp], #16 */
    } else {
        if (sh_nat_u32(nc, rv_i(0, 2u, 3u, reg, 0x03u)) < 0) return -1; /* ld reg, 0(sp) */
        return sh_nat_u32(nc, rv_i(8, 2u, 0u, 2u, 0x13u));              /* addi sp, sp, 8 */
    }
}

static int sh_nat_pop_acc(sh_native_ctx_t* nc) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) return sh_nat_pop_reg(nc, 0u);  /* rax */
    if (nc->target == ESHKOL_OS_TARGET_AARCH64) return sh_nat_pop_reg(nc, 0u); /* x0 */
    return sh_nat_pop_reg(nc, 10u);                                             /* a0 */
}

static int sh_nat_push_imm(sh_native_ctx_t* nc, int64_t val) {
    uint32_t acc = (nc->target == ESHKOL_OS_TARGET_RISCV64) ? 10u : 0u;
    if (sh_nat_load_imm_reg(nc, acc, val) < 0) return -1;
    return sh_nat_push_acc(nc);
}

static int sh_nat_prologue(sh_native_ctx_t* nc) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t b[4] = {0x55u, 0x48u, 0x89u, 0xE5u}; /* push rbp; mov rbp, rsp */
        return sh_nat_bytes(nc, b, 4u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        if (sh_nat_u32(nc, 0xA9BF7BFDu) < 0) return -1; /* stp x29, x30, [sp, #-16]! */
        return sh_nat_u32(nc, 0x910003FDu);              /* mov x29, sp */
    } else {
        if (sh_nat_u32(nc, rv_i(-16, 2u, 0u, 2u, 0x13u)) < 0) return -1; /* addi sp, sp, -16 */
        if (sh_nat_u32(nc, rv_s(8, 1u, 2u, 3u, 0x23u)) < 0) return -1;   /* sd ra, 8(sp) */
        if (sh_nat_u32(nc, rv_s(0, 8u, 2u, 3u, 0x23u)) < 0) return -1;   /* sd s0, 0(sp) */
        return sh_nat_u32(nc, rv_i(0, 2u, 0u, 8u, 0x13u));               /* addi s0, sp, 0 */
    }
}

static int sh_nat_epilogue(sh_native_ctx_t* nc) {
    if (sh_nat_pop_acc(nc) < 0) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t b[5] = {0x48u, 0x89u, 0xECu, 0x5Du, 0xC3u}; /* mov rsp, rbp; pop rbp; ret */
        return sh_nat_bytes(nc, b, 5u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        if (sh_nat_u32(nc, 0x910003BFu) < 0) return -1; /* mov sp, x29 */
        if (sh_nat_u32(nc, 0xA8C17BFDu) < 0) return -1; /* ldp x29, x30, [sp], #16 */
        return sh_nat_u32(nc, 0xD65F03C0u);              /* ret */
    } else {
        if (sh_nat_u32(nc, rv_i(0, 8u, 0u, 2u, 0x13u)) < 0) return -1;   /* addi sp, s0, 0 */
        if (sh_nat_u32(nc, rv_i(0, 2u, 3u, 8u, 0x03u)) < 0) return -1;   /* ld s0, 0(sp) */
        if (sh_nat_u32(nc, rv_i(8, 2u, 3u, 1u, 0x03u)) < 0) return -1;   /* ld ra, 8(sp) */
        if (sh_nat_u32(nc, rv_i(16, 2u, 0u, 2u, 0x13u)) < 0) return -1;  /* addi sp, sp, 16 */
        return sh_nat_u32(nc, rv_i(0, 1u, 0u, 0u, 0x67u));               /* jalr zero, ra, 0 */
    }
}

static int sh_nat_load_fp_offset(sh_native_ctx_t* nc, int32_t disp) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        uint8_t b[7];
        b[0] = 0x48u; b[1] = 0x8Bu; b[2] = 0x85u; /* mov rax, [rbp + disp32] */
        sh_put_u32_le(b + 3u, (uint32_t)disp);
        if (sh_nat_bytes(nc, b, 7u) < 0) return -1;
        return sh_nat_push_acc(nc);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        if (sh_nat_load_imm_reg(nc, 9u, (int64_t)disp) < 0) return -1;
        if (sh_nat_u32(nc, 0x8B0903A9u) < 0) return -1; /* add x9, x29, x9 */
        if (sh_nat_u32(nc, 0xF9400120u) < 0) return -1; /* ldr x0, [x9] */
        return sh_nat_push_acc(nc);
    } else {
        if (disp >= -2048 && disp <= 2047) {
            if (sh_nat_u32(nc, rv_i(disp, 8u, 3u, 10u, 0x03u)) < 0) return -1; /* ld a0, disp(s0) */
        } else {
            if (sh_nat_load_imm_reg(nc, 5u, (int64_t)disp) < 0) return -1;
            if (sh_nat_u32(nc, rv_r(0u, 5u, 8u, 0u, 5u, 0x33u)) < 0) return -1; /* add t0, s0, t0 */
            if (sh_nat_u32(nc, rv_i(0, 5u, 3u, 10u, 0x03u)) < 0) return -1;     /* ld a0, 0(t0) */
        }
        return sh_nat_push_acc(nc);
    }
}

static int sh_nat_add_sp(sh_native_ctx_t* nc, uint32_t bytes) {
    if (bytes == 0u) return 0;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        uint8_t b[7];
        b[0] = 0x48u; b[1] = 0x81u; b[2] = 0xC4u; /* add rsp, imm32 */
        sh_put_u32_le(b + 3u, bytes);
        return sh_nat_bytes(nc, b, 7u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        while (bytes > 0u) {
            uint32_t chunk = bytes > 4080u ? 4080u : bytes;
            if (sh_nat_u32(nc, 0x910003FFu | ((chunk & 0xFFFu) << 10)) < 0) return -1;
            bytes -= chunk;
        }
        return 0;
    } else {
        while (bytes > 0u) {
            uint32_t chunk = bytes > 2040u ? 2040u : bytes;
            if (sh_nat_u32(nc, rv_i((int32_t)chunk, 2u, 0u, 2u, 0x13u)) < 0) return -1;
            bytes -= chunk;
        }
        return 0;
    }
}

static int sh_nat_emit_call(sh_native_ctx_t* nc, uint32_t target_fi) {
    uint32_t off = nc->text_len;
    if (sh_nat_add_patch(nc, SH_PATCH_CALL_FUNC, off, target_fi) < 0) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t b[5] = {0xE8u, 0u, 0u, 0u, 0u}; /* call rel32 */
        return sh_nat_bytes(nc, b, 5u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        return sh_nat_u32(nc, 0x94000000u); /* bl #0 */
    } else {
        return sh_nat_u32(nc, rv_j(0, 1u)); /* jal ra, 0 */
    }
}

static int sh_nat_emit_jz(sh_native_ctx_t* nc, uint32_t* out_patch_idx) {
    if (sh_nat_pop_acc(nc) < 0) return -1;
    if (nc->n_patches >= SH_MAX_NATIVE_PATCHES) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t tst[3] = {0x48u, 0x85u, 0xC0u}; /* test rax, rax */
        if (sh_nat_bytes(nc, tst, 3u) < 0) return -1;
        *out_patch_idx = nc->n_patches;
        if (sh_nat_add_patch(nc, SH_PATCH_JZ, nc->text_len, 0u) < 0) return -1;
        const uint8_t jz[6] = {0x0Fu, 0x84u, 0u, 0u, 0u, 0u}; /* jz rel32 */
        return sh_nat_bytes(nc, jz, 6u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        *out_patch_idx = nc->n_patches;
        if (sh_nat_add_patch(nc, SH_PATCH_JZ, nc->text_len, 0u) < 0) return -1;
        return sh_nat_u32(nc, 0xB4000000u); /* cbz x0, #0 */
    } else {
        /* bne a0, zero, +8 ; jal zero, target */
        if (sh_nat_u32(nc, rv_b(8, 0u, 10u, 1u)) < 0) return -1;
        *out_patch_idx = nc->n_patches;
        if (sh_nat_add_patch(nc, SH_PATCH_JUMP, nc->text_len, 0u) < 0) return -1;
        return sh_nat_u32(nc, rv_j(0, 0u));
    }
}

static int sh_nat_emit_jmp(sh_native_ctx_t* nc, uint32_t* out_patch_idx) {
    if (nc->n_patches >= SH_MAX_NATIVE_PATCHES) return -1;
    *out_patch_idx = nc->n_patches;
    if (sh_nat_add_patch(nc, SH_PATCH_JUMP, nc->text_len, 0u) < 0) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t j[5] = {0xE9u, 0u, 0u, 0u, 0u}; /* jmp rel32 */
        return sh_nat_bytes(nc, j, 5u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        return sh_nat_u32(nc, 0x14000000u); /* b #0 */
    } else {
        return sh_nat_u32(nc, rv_j(0, 0u)); /* jal zero, 0 */
    }
}

static int sh_nat_emit_binop(sh_native_ctx_t* nc, uint8_t vm_op) {
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        if (sh_nat_pop_reg(nc, 1u) < 0) return -1; /* pop rcx (rhs) */
        if (sh_nat_pop_reg(nc, 0u) < 0) return -1; /* pop rax (lhs) */
        switch (vm_op) {
        case SH_OP_ADD: { const uint8_t b[3] = {0x48u, 0x01u, 0xC8u}; if (sh_nat_bytes(nc, b, 3u) < 0) return -1; break; }
        case SH_OP_SUB: { const uint8_t b[3] = {0x48u, 0x29u, 0xC8u}; if (sh_nat_bytes(nc, b, 3u) < 0) return -1; break; }
        case SH_OP_MUL: { const uint8_t b[4] = {0x48u, 0x0Fu, 0xAFu, 0xC1u}; if (sh_nat_bytes(nc, b, 4u) < 0) return -1; break; }
        case SH_OP_DIV: { const uint8_t b[5] = {0x48u, 0x99u, 0x48u, 0xF7u, 0xF9u}; if (sh_nat_bytes(nc, b, 5u) < 0) return -1; break; }
        case SH_OP_MOD: { const uint8_t b[8] = {0x48u, 0x99u, 0x48u, 0xF7u, 0xF9u, 0x48u, 0x89u, 0xD0u}; if (sh_nat_bytes(nc, b, 8u) < 0) return -1; break; }
        case SH_OP_EQ:
        case SH_OP_LT:
        case SH_OP_LE:
        case SH_OP_GT:
        case SH_OP_GE: {
            uint8_t setcc = 0x94u;
            if (vm_op == SH_OP_LT) setcc = 0x9Cu;
            else if (vm_op == SH_OP_LE) setcc = 0x9Eu;
            else if (vm_op == SH_OP_GT) setcc = 0x9Fu;
            else if (vm_op == SH_OP_GE) setcc = 0x9Du;
            const uint8_t b[10] = {0x48u, 0x39u, 0xC8u, 0x0Fu, setcc, 0xC0u, 0x48u, 0x0Fu, 0xB6u, 0xC0u};
            if (sh_nat_bytes(nc, b, 10u) < 0) return -1;
            break;
        }
        default: return -1;
        }
        return sh_nat_push_acc(nc);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        if (sh_nat_pop_reg(nc, 1u) < 0) return -1; /* x1 = rhs */
        if (sh_nat_pop_reg(nc, 0u) < 0) return -1; /* x0 = lhs */
        switch (vm_op) {
        case SH_OP_ADD: if (sh_nat_u32(nc, 0x8B010000u) < 0) return -1; break;
        case SH_OP_SUB: if (sh_nat_u32(nc, 0xCB010000u) < 0) return -1; break;
        case SH_OP_MUL: if (sh_nat_u32(nc, 0x9B017C00u) < 0) return -1; break;
        case SH_OP_DIV: if (sh_nat_u32(nc, 0x9AC10C00u) < 0) return -1; break;
        case SH_OP_MOD:
            if (sh_nat_u32(nc, 0x9AC10C02u) < 0) return -1; /* sdiv x2, x0, x1 */
            if (sh_nat_u32(nc, 0x9B018040u) < 0) return -1; /* msub x0, x2, x1, x0 */
            break;
        case SH_OP_EQ:
        case SH_OP_LT:
        case SH_OP_LE:
        case SH_OP_GT:
        case SH_OP_GE: {
            uint32_t csinc = 0x9A9F17E0u;
            if (vm_op == SH_OP_LT) csinc = 0x9A9FA7E0u;
            else if (vm_op == SH_OP_LE) csinc = 0x9A9FC7E0u;
            else if (vm_op == SH_OP_GT) csinc = 0x9A9FD7E0u;
            else if (vm_op == SH_OP_GE) csinc = 0x9A9FB7E0u;
            if (sh_nat_u32(nc, 0xEB01001Fu) < 0) return -1; /* cmp x0, x1 */
            if (sh_nat_u32(nc, csinc) < 0) return -1;       /* cset x0, cond */
            break;
        }
        default: return -1;
        }
        return sh_nat_push_acc(nc);
    } else {
        if (sh_nat_pop_reg(nc, 6u) < 0) return -1;  /* t1 = rhs */
        if (sh_nat_pop_reg(nc, 10u) < 0) return -1; /* a0 = lhs */
        switch (vm_op) {
        case SH_OP_ADD: if (sh_nat_u32(nc, rv_r(0x00u, 6u, 10u, 0u, 10u, 0x33u)) < 0) return -1; break;
        case SH_OP_SUB: if (sh_nat_u32(nc, rv_r(0x20u, 6u, 10u, 0u, 10u, 0x33u)) < 0) return -1; break;
        case SH_OP_MUL: if (sh_nat_u32(nc, rv_r(0x01u, 6u, 10u, 0u, 10u, 0x33u)) < 0) return -1; break;
        case SH_OP_DIV: if (sh_nat_u32(nc, rv_r(0x01u, 6u, 10u, 4u, 10u, 0x33u)) < 0) return -1; break;
        case SH_OP_MOD: if (sh_nat_u32(nc, rv_r(0x01u, 6u, 10u, 6u, 10u, 0x33u)) < 0) return -1; break;
        case SH_OP_EQ:
            if (sh_nat_u32(nc, rv_r(0x20u, 6u, 10u, 0u, 10u, 0x33u)) < 0) return -1;
            if (sh_nat_u32(nc, rv_i(1, 10u, 3u, 10u, 0x13u)) < 0) return -1; /* sltiu a0, a0, 1 */
            break;
        case SH_OP_LT:
            if (sh_nat_u32(nc, rv_r(0x00u, 6u, 10u, 2u, 10u, 0x33u)) < 0) return -1; /* slt a0, a0, t1 */
            break;
        case SH_OP_GT:
            if (sh_nat_u32(nc, rv_r(0x00u, 10u, 6u, 2u, 10u, 0x33u)) < 0) return -1; /* slt a0, t1, a0 */
            break;
        case SH_OP_LE:
            if (sh_nat_u32(nc, rv_r(0x00u, 10u, 6u, 2u, 10u, 0x33u)) < 0) return -1; /* slt a0, t1, a0 */
            if (sh_nat_u32(nc, rv_i(1, 10u, 4u, 10u, 0x13u)) < 0) return -1;         /* xori a0, a0, 1 */
            break;
        case SH_OP_GE:
            if (sh_nat_u32(nc, rv_r(0x00u, 6u, 10u, 2u, 10u, 0x33u)) < 0) return -1; /* slt a0, a0, t1 */
            if (sh_nat_u32(nc, rv_i(1, 10u, 4u, 10u, 0x13u)) < 0) return -1;         /* xori a0, a0, 1 */
            break;
        default: return -1;
        }
        return sh_nat_push_acc(nc);
    }
}

static int sh_nat_emit_unop(sh_native_ctx_t* nc, uint8_t vm_op) {
    if (sh_nat_pop_acc(nc) < 0) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        if (vm_op == SH_OP_NEG) {
            const uint8_t b[3] = {0x48u, 0xF7u, 0xD8u}; /* neg rax */
            if (sh_nat_bytes(nc, b, 3u) < 0) return -1;
        } else if (vm_op == SH_OP_NOT) {
            const uint8_t b[10] = {0x48u, 0x85u, 0xC0u, 0x0Fu, 0x94u, 0xC0u, 0x48u, 0x0Fu, 0xB6u, 0xC0u};
            if (sh_nat_bytes(nc, b, 10u) < 0) return -1;
        } else if (vm_op == SH_OP_ABS) {
            const uint8_t b[13] = {
                0x48u, 0x89u, 0xC1u,       /* mov rcx, rax */
                0x48u, 0xC1u, 0xF9u, 0x3Fu,/* sar rcx, 63 */
                0x48u, 0x31u, 0xC8u,       /* xor rax, rcx */
                0x48u, 0x29u, 0xC8u        /* sub rax, rcx */
            };
            if (sh_nat_bytes(nc, b, 13u) < 0) return -1;
        } else {
            return -1;
        }
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        if (vm_op == SH_OP_NEG) {
            if (sh_nat_u32(nc, 0xCB0003E0u) < 0) return -1; /* neg x0, x0 */
        } else if (vm_op == SH_OP_NOT) {
            if (sh_nat_u32(nc, 0xF100001Fu) < 0) return -1; /* cmp x0, #0 */
            if (sh_nat_u32(nc, 0x9A9F17E0u) < 0) return -1; /* cset x0, eq */
        } else if (vm_op == SH_OP_ABS) {
            if (sh_nat_u32(nc, 0x937FFC01u) < 0) return -1; /* asr x1, x0, #63 */
            if (sh_nat_u32(nc, 0xCA010000u) < 0) return -1; /* eor x0, x0, x1 */
            if (sh_nat_u32(nc, 0xCB010000u) < 0) return -1; /* sub x0, x0, x1 */
        } else {
            return -1;
        }
    } else {
        if (vm_op == SH_OP_NEG) {
            if (sh_nat_u32(nc, rv_r(0x20u, 10u, 0u, 0u, 10u, 0x33u)) < 0) return -1; /* sub a0, zero, a0 */
        } else if (vm_op == SH_OP_NOT) {
            if (sh_nat_u32(nc, rv_i(1, 10u, 3u, 10u, 0x13u)) < 0) return -1; /* sltiu a0, a0, 1 */
        } else if (vm_op == SH_OP_ABS) {
            if (sh_nat_u32(nc, rv_i(0x43F, 10u, 5u, 6u, 0x13u)) < 0) return -1;      /* srai t1, a0, 63 */
            if (sh_nat_u32(nc, rv_r(0x00u, 6u, 10u, 4u, 10u, 0x33u)) < 0) return -1; /* xor a0, a0, t1 */
            if (sh_nat_u32(nc, rv_r(0x20u, 6u, 10u, 0u, 10u, 0x33u)) < 0) return -1; /* sub a0, a0, t1 */
        } else {
            return -1;
        }
    }
    return sh_nat_push_acc(nc);
}

static int sh_nat_emit_syscall(sh_native_ctx_t* nc, uint32_t sysno, uint32_t argc) {
    /* Pop arguments in reverse order into ISA syscall registers (os_syscall_abi.h) */
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        static const uint32_t x64_regs[6] = {7u, 6u, 2u, 10u, 8u, 9u}; /* rdi, rsi, rdx, r10, r8, r9 */
        for (int32_t i = (int32_t)argc - 1; i >= 0; i--) {
            if (sh_nat_pop_reg(nc, x64_regs[i]) < 0) return -1;
        }
        if (sh_nat_load_imm_reg(nc, 0u, (int64_t)sysno) < 0) return -1; /* rax = sysno */
        const uint8_t sc[2] = {0x0Fu, 0x05u};                           /* syscall */
        if (sh_nat_bytes(nc, sc, 2u) < 0) return -1;
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        for (int32_t i = (int32_t)argc - 1; i >= 0; i--) {
            if (sh_nat_pop_reg(nc, (uint32_t)i) < 0) return -1; /* x0..x5 */
        }
        if (sh_nat_load_imm_reg(nc, 8u, (int64_t)sysno) < 0) return -1; /* x8 = sysno */
        if (sh_nat_u32(nc, 0xD4000001u) < 0) return -1;                 /* svc #0 */
    } else {
        for (int32_t i = (int32_t)argc - 1; i >= 0; i--) {
            if (sh_nat_pop_reg(nc, 10u + (uint32_t)i) < 0) return -1; /* a0..a5 */
        }
        if (sh_nat_load_imm_reg(nc, 17u, (int64_t)sysno) < 0) return -1; /* a7 = sysno */
        if (sh_nat_u32(nc, 0x00000073u) < 0) return -1;                  /* ecall */
    }
    return sh_nat_push_acc(nc);
}

static int sh_nat_emit_start_stub(sh_native_ctx_t* nc) {
    /* _start: call main (func 0), then invoke ESHKOL_SYS_TASK_EXIT(ret) */
    if (sh_nat_emit_call(nc, 0u) < 0) return -1;
    if (nc->target == ESHKOL_OS_TARGET_X86_64) {
        const uint8_t mov_rdi_rax[3] = {0x48u, 0x89u, 0xC7u}; /* mov rdi, rax */
        if (sh_nat_bytes(nc, mov_rdi_rax, 3u) < 0) return -1;
        if (sh_nat_load_imm_reg(nc, 0u, (int64_t)ESHKOL_SYS_TASK_EXIT) < 0) return -1;
        const uint8_t sc_trap[4] = {0x0Fu, 0x05u, 0x0Fu, 0x0Bu}; /* syscall; ud2 */
        return sh_nat_bytes(nc, sc_trap, 4u);
    } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
        /* x0 already holds return value of main */
        if (sh_nat_load_imm_reg(nc, 8u, (int64_t)ESHKOL_SYS_TASK_EXIT) < 0) return -1;
        if (sh_nat_u32(nc, 0xD4000001u) < 0) return -1; /* svc #0 */
        return sh_nat_u32(nc, 0xD4200000u);              /* brk #0 */
    } else {
        /* a0 already holds return value of main */
        if (sh_nat_load_imm_reg(nc, 17u, (int64_t)ESHKOL_SYS_TASK_EXIT) < 0) return -1;
        if (sh_nat_u32(nc, 0x00000073u) < 0) return -1; /* ecall */
        return sh_nat_u32(nc, 0x00100073u);              /* ebreak */
    }
}

static int sh_nat_find_local_disp(const sh_native_ctx_t* nc, const char* name, uint32_t len, int32_t* out_disp) {
    int32_t slot_sz = (nc->target == ESHKOL_OS_TARGET_AARCH64) ? 16 : 8;
    for (int i = (int)nc->n_locals - 1; i >= 0; i--) {
        const char* ln = nc->prog->strpool + nc->locals[i].name_off;
        if (sh_memeq(ln, nc->locals[i].name_len, name, len)) {
            uint32_t slot = nc->locals[i].slot;
            if (slot < nc->n_params) {
                /* Param i sits above saved (FP, RA) pair at +16 + (n_params - 1 - i)*slot_sz */
                *out_disp = 16 + (int32_t)(nc->n_params - 1u - slot) * slot_sz;
            } else {
                /* Let local k (0-based above params) sits below FP at -(k + 1)*slot_sz */
                uint32_t k = slot - nc->n_params;
                *out_disp = -((int32_t)(k + 1u) * slot_sz);
            }
            return 1;
        }
    }
    return 0;
}

static eshkol_os_self_host_status_t sh_nat_compile_expr(sh_native_ctx_t* nc, int32_t node_idx);

static eshkol_os_self_host_status_t sh_nat_compile_seq(sh_native_ctx_t* nc,
                                                       int32_t first,
                                                       uint32_t count) {
    if (count == 0u) {
        return sh_nat_push_imm(nc, 0) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    }
    int32_t cur = first;
    for (uint32_t i = 0u; i < count; i++) {
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cur);
        if (st != ESHKOL_SH_OK) return st;
        if (i + 1u < count) {
            if (sh_nat_pop_acc(nc) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        cur = nc->prog->nodes[cur].next_sibling;
    }
    return ESHKOL_SH_OK;
}

static eshkol_os_self_host_status_t sh_nat_compile_expr(sh_native_ctx_t* nc, int32_t node_idx) {
    sh_prog_t* p = nc->prog;
    const sh_node_t* n = &p->nodes[node_idx];
    uint32_t slot_sz = (nc->target == ESHKOL_OS_TARGET_AARCH64) ? 16u : 8u;

    switch (n->kind) {
    case SH_NODE_INT:
        return sh_nat_push_imm(nc, n->as.iv) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    case SH_NODE_BOOL:
        return sh_nat_push_imm(nc, n->as.bv ? 1 : 0) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    case SH_NODE_NIL:
        return sh_nat_push_imm(nc, 0) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    case SH_NODE_FLOAT:
        return sh_nat_push_imm(nc, (int64_t)n->as.fv) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    case SH_NODE_SYMBOL: {
        const char* s = p->strpool + n->as.str.off;
        uint32_t len = n->as.str.len;
        int32_t disp = 0;
        if (sh_nat_find_local_disp(nc, s, len, &disp)) {
            return sh_nat_load_fp_offset(nc, disp) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
        }
        int fi = sh_find_func(p, s, len);
        if (fi >= 0 && p->funcs[fi].is_value_def) {
            if (sh_nat_emit_call(nc, (uint32_t)fi) < 0 || sh_nat_push_acc(nc) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            return ESHKOL_SH_OK;
        }
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_UNBOUND_SYMBOL;
    }
    case SH_NODE_LIST:
        break;
    default:
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_UNSUPPORTED_FORM;
    }

    if (n->as.list.count == 0u) {
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_SYNTAX;
    }
    int32_t head = n->as.list.first_child;
    if (p->nodes[head].kind != SH_NODE_SYMBOL) {
        sh_set_err(p, p->nodes[head].line, p->nodes[head].col);
        return ESHKOL_SH_ERR_UNSUPPORTED_FORM;
    }
    const char* op_str = p->strpool + p->nodes[head].as.str.off;
    uint32_t op_len = p->nodes[head].as.str.len;
    uint32_t argc = n->as.list.count - 1u;
    int32_t first_arg = p->nodes[head].next_sibling;

    if (sh_streq_lit(op_str, op_len, "if")) {
        if (argc != 2u && argc != 3u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cond_n = first_arg;
        int32_t then_n = p->nodes[cond_n].next_sibling;
        int32_t else_n = (argc == 3u) ? p->nodes[then_n].next_sibling : -1;

        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cond_n);
        if (st != ESHKOL_SH_OK) return st;
        uint32_t jz_patch = 0u;
        if (sh_nat_emit_jz(nc, &jz_patch) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;

        st = sh_nat_compile_expr(nc, then_n);
        if (st != ESHKOL_SH_OK) return st;
        uint32_t jmp_patch = 0u;
        if (sh_nat_emit_jmp(nc, &jmp_patch) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;

        nc->patches[jz_patch].target = nc->text_len;
        if (else_n >= 0) {
            st = sh_nat_compile_expr(nc, else_n);
            if (st != ESHKOL_SH_OK) return st;
        } else {
            if (sh_nat_push_imm(nc, 0) < 0) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
        nc->patches[jmp_patch].target = nc->text_len;
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "begin")) {
        return sh_nat_compile_seq(nc, first_arg, argc);
    }

    if (sh_streq_lit(op_str, op_len, "let") || sh_streq_lit(op_str, op_len, "let*")) {
        int is_star = (op_len == 4u);
        if (argc < 2u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        int32_t second = first_arg;
        /* Named let */
        if (!is_star && p->nodes[second].kind == SH_NODE_SYMBOL) {
            if (argc < 3u) {
                sh_set_err(p, n->line, n->col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            int32_t binds = p->nodes[second].next_sibling;
            if (p->nodes[binds].kind != SH_NODE_LIST) {
                sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            uint32_t n_binds = p->nodes[binds].as.list.count;
            if (n_binds > SH_MAX_PARAMS || p->n_funcs >= SH_MAX_FUNCS) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            uint32_t fi = p->n_funcs++;
            sh_zero(&p->funcs[fi], sizeof(sh_func_def_t));
            p->funcs[fi].name_off = p->nodes[second].as.str.off;
            p->funcs[fi].name_len = p->nodes[second].as.str.len;
            p->funcs[fi].n_params = n_binds;
            p->funcs[fi].body_first = p->nodes[binds].next_sibling;
            p->funcs[fi].body_count = argc - 2u;

            int32_t bnode = p->nodes[binds].as.list.first_child;
            for (uint32_t i = 0u; i < n_binds; i++) {
                if (p->nodes[bnode].kind != SH_NODE_LIST || p->nodes[bnode].as.list.count != 2u) {
                    sh_set_err(p, p->nodes[bnode].line, p->nodes[bnode].col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                int32_t bname = p->nodes[bnode].as.list.first_child;
                int32_t bval = p->nodes[bname].next_sibling;
                if (p->nodes[bname].kind != SH_NODE_SYMBOL) {
                    sh_set_err(p, p->nodes[bname].line, p->nodes[bname].col);
                    return ESHKOL_SH_ERR_SYNTAX;
                }
                p->funcs[fi].param_off[i] = p->nodes[bname].as.str.off;
                p->funcs[fi].param_len[i] = p->nodes[bname].as.str.len;
                eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, bval);
                if (st != ESHKOL_SH_OK) return st;
                bnode = p->nodes[bnode].next_sibling;
            }
            if (sh_nat_emit_call(nc, fi) < 0 ||
                sh_nat_add_sp(nc, n_binds * slot_sz) < 0 ||
                sh_nat_push_acc(nc) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
            return ESHKOL_SH_OK;
        }

        int32_t binds = second;
        if (p->nodes[binds].kind != SH_NODE_LIST) {
            sh_set_err(p, p->nodes[binds].line, p->nodes[binds].col);
            return ESHKOL_SH_ERR_SYNTAX;
        }
        uint32_t n_binds = p->nodes[binds].as.list.count;
        if (nc->n_locals + n_binds > SH_MAX_LOCALS) return ESHKOL_SH_ERR_LIMIT_EXCEEDED;

        uint32_t saved_locals = nc->n_locals;
        uint32_t saved_let_depth = nc->let_depth;
        uint32_t pending_off[SH_MAX_LOCALS];
        uint32_t pending_len[SH_MAX_LOCALS];

        int32_t bnode = p->nodes[binds].as.list.first_child;
        for (uint32_t i = 0u; i < n_binds; i++) {
            if (p->nodes[bnode].kind != SH_NODE_LIST || p->nodes[bnode].as.list.count != 2u) {
                sh_set_err(p, p->nodes[bnode].line, p->nodes[bnode].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            int32_t bname = p->nodes[bnode].as.list.first_child;
            int32_t bval = p->nodes[bname].next_sibling;
            if (p->nodes[bname].kind != SH_NODE_SYMBOL) {
                sh_set_err(p, p->nodes[bname].line, p->nodes[bname].col);
                return ESHKOL_SH_ERR_SYNTAX;
            }
            eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, bval);
            if (st != ESHKOL_SH_OK) return st;
            if (is_star) {
                nc->locals[nc->n_locals].name_off = p->nodes[bname].as.str.off;
                nc->locals[nc->n_locals].name_len = p->nodes[bname].as.str.len;
                nc->locals[nc->n_locals].slot = nc->n_params + nc->let_depth;
                nc->n_locals++;
                nc->let_depth++;
            } else {
                pending_off[i] = p->nodes[bname].as.str.off;
                pending_len[i] = p->nodes[bname].as.str.len;
            }
            bnode = p->nodes[bnode].next_sibling;
        }
        if (!is_star) {
            for (uint32_t i = 0u; i < n_binds; i++) {
                nc->locals[nc->n_locals].name_off = pending_off[i];
                nc->locals[nc->n_locals].name_len = pending_len[i];
                nc->locals[nc->n_locals].slot = nc->n_params + nc->let_depth;
                nc->n_locals++;
                nc->let_depth++;
            }
        }

        eshkol_os_self_host_status_t st = sh_nat_compile_seq(
            nc, p->nodes[binds].next_sibling, argc - 1u);
        nc->n_locals = saved_locals;
        nc->let_depth = saved_let_depth;
        if (st != ESHKOL_SH_OK) return st;

        if (n_binds > 0u) {
            if (sh_nat_pop_acc(nc) < 0 ||
                sh_nat_add_sp(nc, n_binds * slot_sz) < 0 ||
                sh_nat_push_acc(nc) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
        }
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "os-syscall")) {
        if (argc < 1u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        uint32_t sysno = 0u;
        int32_t vm_fid = 0;
        uint32_t expected_args = 0u;
        if (!sh_lookup_syscall(p, first_arg, &sysno, &vm_fid, &expected_args)) {
            sh_set_err(p, p->nodes[first_arg].line, p->nodes[first_arg].col);
            return ESHKOL_SH_ERR_INVALID_SYSCALL;
        }
        (void)vm_fid;
        if (argc - 1u != expected_args) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cur = p->nodes[first_arg].next_sibling;
        for (uint32_t i = 0u; i < expected_args; i++) {
            eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cur);
            if (st != ESHKOL_SH_OK) return st;
            cur = p->nodes[cur].next_sibling;
        }
        return sh_nat_emit_syscall(nc, sysno, expected_args) < 0
                   ? ESHKOL_SH_ERR_LIMIT_EXCEEDED
                   : ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "+") || sh_streq_lit(op_str, op_len, "*")) {
        int is_add = (op_str[0] == '+');
        if (argc == 0u) {
            return sh_nat_push_imm(nc, is_add ? 0 : 1) < 0
                       ? ESHKOL_SH_ERR_LIMIT_EXCEEDED
                       : ESHKOL_SH_OK;
        }
        int32_t cur = first_arg;
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cur);
        if (st != ESHKOL_SH_OK) return st;
        for (uint32_t i = 1u; i < argc; i++) {
            cur = p->nodes[cur].next_sibling;
            st = sh_nat_compile_expr(nc, cur);
            if (st != ESHKOL_SH_OK) return st;
            if (sh_nat_emit_binop(nc, is_add ? SH_OP_ADD : SH_OP_MUL) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
        }
        return ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "-") || sh_streq_lit(op_str, op_len, "/")) {
        int is_sub = (op_str[0] == '-');
        if (argc == 0u || (!is_sub && argc < 2u)) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t cur = first_arg;
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cur);
        if (st != ESHKOL_SH_OK) return st;
        if (is_sub && argc == 1u) {
            return sh_nat_emit_unop(nc, SH_OP_NEG) < 0
                       ? ESHKOL_SH_ERR_LIMIT_EXCEEDED
                       : ESHKOL_SH_OK;
        }
        for (uint32_t i = 1u; i < argc; i++) {
            cur = p->nodes[cur].next_sibling;
            st = sh_nat_compile_expr(nc, cur);
            if (st != ESHKOL_SH_OK) return st;
            if (sh_nat_emit_binop(nc, is_sub ? SH_OP_SUB : SH_OP_DIV) < 0) {
                return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
            }
        }
        return ESHKOL_SH_OK;
    }

    uint8_t bin_op = 0u;
    if (sh_streq_lit(op_str, op_len, "modulo") || sh_streq_lit(op_str, op_len, "remainder")) bin_op = SH_OP_MOD;
    else if (sh_streq_lit(op_str, op_len, "="))  bin_op = SH_OP_EQ;
    else if (sh_streq_lit(op_str, op_len, "<"))  bin_op = SH_OP_LT;
    else if (sh_streq_lit(op_str, op_len, "<=")) bin_op = SH_OP_LE;
    else if (sh_streq_lit(op_str, op_len, ">"))  bin_op = SH_OP_GT;
    else if (sh_streq_lit(op_str, op_len, ">=")) bin_op = SH_OP_GE;
    if (bin_op != 0u) {
        if (argc != 2u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        int32_t a1 = first_arg;
        int32_t a2 = p->nodes[a1].next_sibling;
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, a1);
        if (st != ESHKOL_SH_OK) return st;
        st = sh_nat_compile_expr(nc, a2);
        if (st != ESHKOL_SH_OK) return st;
        return sh_nat_emit_binop(nc, bin_op) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    }

    if (sh_streq_lit(op_str, op_len, "not") || sh_streq_lit(op_str, op_len, "abs")) {
        if (argc != 1u) {
            sh_set_err(p, n->line, n->col);
            return ESHKOL_SH_ERR_ARITY;
        }
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, first_arg);
        if (st != ESHKOL_SH_OK) return st;
        uint8_t uop = (op_str[0] == 'n') ? SH_OP_NOT : SH_OP_ABS;
        return sh_nat_emit_unop(nc, uop) < 0 ? ESHKOL_SH_ERR_LIMIT_EXCEEDED : ESHKOL_SH_OK;
    }

    int fi = sh_find_func(p, op_str, op_len);
    if (fi < 0) {
        sh_set_err(p, p->nodes[head].line, p->nodes[head].col);
        return ESHKOL_SH_ERR_UNBOUND_SYMBOL;
    }
    if (argc != p->funcs[fi].n_params) {
        sh_set_err(p, n->line, n->col);
        return ESHKOL_SH_ERR_ARITY;
    }
    int32_t cur = first_arg;
    for (uint32_t i = 0u; i < argc; i++) {
        eshkol_os_self_host_status_t st = sh_nat_compile_expr(nc, cur);
        if (st != ESHKOL_SH_OK) return st;
        cur = p->nodes[cur].next_sibling;
    }
    if (sh_nat_emit_call(nc, (uint32_t)fi) < 0 ||
        sh_nat_add_sp(nc, argc * slot_sz) < 0 ||
        sh_nat_push_acc(nc) < 0) {
        return ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }
    return ESHKOL_SH_OK;
}

static int sh_nat_apply_patches(sh_native_ctx_t* nc) {
    for (uint32_t i = 0u; i < nc->n_patches; i++) {
        const sh_native_patch_t* pt = &nc->patches[i];
        uint32_t target_off = (pt->kind == SH_PATCH_CALL_FUNC)
                                  ? nc->func_offsets[pt->target]
                                  : pt->target;
        if (nc->target == ESHKOL_OS_TARGET_X86_64) {
            uint32_t next_ip = (pt->kind == SH_PATCH_JZ) ? (pt->offset + 6u) : (pt->offset + 5u);
            int32_t rel = (int32_t)target_off - (int32_t)next_ip;
            uint32_t imm_off = (pt->kind == SH_PATCH_JZ) ? (pt->offset + 2u) : (pt->offset + 1u);
            sh_put_u32_le(nc->text + imm_off, (uint32_t)rel);
        } else if (nc->target == ESHKOL_OS_TARGET_AARCH64) {
            int32_t rel_bytes = (int32_t)target_off - (int32_t)pt->offset;
            int32_t rel_words = rel_bytes / 4;
            uint32_t ins = 0u;
            if (pt->kind == SH_PATCH_CALL_FUNC) {
                ins = 0x94000000u | ((uint32_t)rel_words & 0x03FFFFFFu); /* bl */
            } else if (pt->kind == SH_PATCH_JUMP) {
                ins = 0x14000000u | ((uint32_t)rel_words & 0x03FFFFFFu); /* b */
            } else {
                ins = 0xB4000000u | (((uint32_t)rel_words & 0x7FFFFu) << 5); /* cbz x0 */
            }
            sh_put_u32_le(nc->text + pt->offset, ins);
        } else {
            int32_t rel_bytes = (int32_t)target_off - (int32_t)pt->offset;
            uint32_t rd = (pt->kind == SH_PATCH_CALL_FUNC) ? 1u : 0u;
            sh_put_u32_le(nc->text + pt->offset, rv_j(rel_bytes, rd));
        }
    }
    return 0;
}

static void sh_write_elf64_phdr(uint8_t* dst,
                                uint32_t p_type,
                                uint32_t p_flags,
                                uint64_t p_offset,
                                uint64_t p_vaddr,
                                uint64_t p_filesz,
                                uint64_t p_memsz,
                                uint64_t p_align) {
    sh_put_u32_le(dst + 0u, p_type);
    sh_put_u32_le(dst + 4u, p_flags);
    sh_put_u64_le(dst + 8u, p_offset);
    sh_put_u64_le(dst + 16u, p_vaddr);
    sh_put_u64_le(dst + 24u, p_vaddr);
    sh_put_u64_le(dst + 32u, p_filesz);
    sh_put_u64_le(dst + 40u, p_memsz);
    sh_put_u64_le(dst + 48u, p_align);
}

static void sh_write_elf64_shdr(uint8_t* dst,
                                uint32_t sh_name,
                                uint32_t sh_type,
                                uint64_t sh_flags,
                                uint64_t sh_addr,
                                uint64_t sh_offset,
                                uint64_t sh_size,
                                uint64_t sh_addralign) {
    sh_zero(dst, 64u);
    sh_put_u32_le(dst + 0u, sh_name);
    sh_put_u32_le(dst + 4u, sh_type);
    sh_put_u64_le(dst + 8u, sh_flags);
    sh_put_u64_le(dst + 16u, sh_addr);
    sh_put_u64_le(dst + 24u, sh_offset);
    sh_put_u64_le(dst + 32u, sh_size);
    sh_put_u64_le(dst + 48u, sh_addralign);
}

/* ── Public API: Compile Eshkol Source to Standalone Static W^X ELF64 ── */

eshkol_os_self_host_status_t eshkol_os_compile_to_elf64(
    const char* source,
    size_t source_len,
    eshkol_os_target_isa_t target,
    void* workspace,
    size_t workspace_bytes,
    uint8_t* out_buf,
    size_t out_cap,
    eshkol_os_compile_result_t* out_result) {
    eshkol_os_compile_result_t res;
    sh_zero(&res, sizeof(res));

    uint16_t e_machine = 0u;
    if (target == ESHKOL_OS_TARGET_X86_64) e_machine = SH_ELF_EM_X86_64;
    else if (target == ESHKOL_OS_TARGET_AARCH64) e_machine = SH_ELF_EM_AARCH64;
    else if (target == ESHKOL_OS_TARGET_RISCV64) e_machine = SH_ELF_EM_RISCV;
    else {
        res.status = ESHKOL_SH_ERR_INVALID_TARGET;
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    if (!source || source_len == 0u || !workspace ||
        workspace_bytes < ESHKOL_OS_SH_MIN_WORKSPACE_BYTES ||
        !out_buf || out_cap < 8192u) {
        res.status = ESHKOL_SH_ERR_INVALID_ARG;
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    sh_prog_t prog;
    eshkol_os_self_host_status_t st = sh_parse_program(
        &prog, source, source_len, workspace, workspace_bytes);
    if (st != ESHKOL_SH_OK) {
        res.status = st;
        res.error_line = prog.err_line;
        res.error_col = prog.err_col;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return st;
    }

    sh_native_ctx_t nc;
    sh_zero(&nc, sizeof(nc));
    nc.prog = &prog;
    nc.target = target;
    nc.text = (uint8_t*)sh_arena_alloc(&prog.arena, SH_MAX_NATIVE_TEXT_BYTES);
    nc.text_cap = SH_MAX_NATIVE_TEXT_BYTES;
    nc.patches = (sh_native_patch_t*)sh_arena_alloc(
        &prog.arena, SH_MAX_NATIVE_PATCHES * sizeof(sh_native_patch_t));
    if (!nc.text || !nc.patches) {
        res.status = ESHKOL_SH_ERR_WORKSPACE_OOM;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    /* Emit _start entry stub at offset 0 of .text (ESHKOL_OS_SH_ELF_TEXT_VADDR) */
    if (sh_nat_emit_start_stub(&nc) < 0) {
        st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
    }

    /* Emit every compiled function in deterministic index order */
    for (uint32_t fi = 0u; st == ESHKOL_SH_OK && fi < prog.n_funcs; fi++) {
        /* 4-byte align function entry points */
        while ((nc.text_len & 3u) != 0u) {
            if (sh_nat_u8(&nc, 0x90u) < 0) { st = ESHKOL_SH_ERR_LIMIT_EXCEEDED; break; }
        }
        if (st != ESHKOL_SH_OK) break;

        nc.func_offsets[fi] = nc.text_len;
        nc.n_locals = 0u;
        nc.let_depth = 0u;

        sh_func_def_t* f = &prog.funcs[fi];
        nc.n_params = f->n_params;
        for (uint32_t pi = 0u; pi < f->n_params; pi++) {
            nc.locals[nc.n_locals].name_off = f->param_off[pi];
            nc.locals[nc.n_locals].name_len = f->param_len[pi];
            nc.locals[nc.n_locals].slot = pi;
            nc.n_locals++;
        }

        if (sh_nat_prologue(&nc) < 0) { st = ESHKOL_SH_ERR_LIMIT_EXCEEDED; break; }

        if (fi == 0u && prog.n_top_exprs > 0u) {
            for (uint32_t ti = 0u; ti < prog.n_top_exprs; ti++) {
                st = sh_nat_compile_expr(&nc, prog.top_exprs[ti]);
                if (st != ESHKOL_SH_OK) break;
                if (ti + 1u < prog.n_top_exprs) {
                    if (sh_nat_pop_acc(&nc) < 0) { st = ESHKOL_SH_ERR_LIMIT_EXCEEDED; break; }
                }
            }
        } else if (f->body_count > 0u) {
            st = sh_nat_compile_seq(&nc, f->body_first, f->body_count);
        } else {
            if (sh_nat_push_imm(&nc, 0) < 0) st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }

        if (st == ESHKOL_SH_OK && sh_nat_epilogue(&nc) < 0) {
            st = ESHKOL_SH_ERR_LIMIT_EXCEEDED;
        }
    }

    if (st != ESHKOL_SH_OK) {
        res.status = st;
        res.error_line = prog.err_line;
        res.error_col = prog.err_col;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return st;
    }

    (void)sh_nat_apply_patches(&nc);

    /* Layout deterministic W^X ELF64 image:
     *   [0x0000 .. 0x003F] Elf64_Ehdr (64 bytes)
     *   [0x0040 .. 0x00AF] 2 x Elf64_Phdr (112 bytes):
     *                      PT_LOAD #0: .text (PF_R | PF_X) at 0x1000 / vaddr 0x401000
     *                      PT_LOAD #1: .data (PF_R | PF_W) at next 4KiB page
     *   [0x1000 ..       ] .text machine code
     *   [data_off ..     ] .data static metadata (16 bytes)
     *   [shstr_off ..    ] .shstrtab ("\0.text\0.data\0.shstrtab\0")
     *   [shdr_off ..     ] 4 x Elf64_Shdr (256 bytes)
     */
    static const uint8_t data_payload[16] = {
        'E', 'S', 'H', 'K', 'O', 'L', '-', 'O', 'S', '-', 'U', '6', 0u, 0u, 0u, 0u
    };
    static const char shstrtab[] = "\0.text\0.data\0.shstrtab";
    const size_t shstrtab_len = sizeof(shstrtab); /* 23 bytes incl. trailing NUL */

    const size_t text_off = (size_t)ESHKOL_OS_SH_ELF_PAGE_SIZE;
    const size_t text_size = (size_t)nc.text_len;
    const size_t data_off = sh_align_up(text_off + text_size, (size_t)ESHKOL_OS_SH_ELF_PAGE_SIZE);
    const size_t data_size = sizeof(data_payload);
    const size_t shstr_off = sh_align_up(data_off + data_size, 8u);
    const size_t shdr_off = sh_align_up(shstr_off + shstrtab_len, 8u);
    const size_t total_size = shdr_off + 4u * 64u;

    if (total_size > out_cap) {
        res.status = ESHKOL_SH_ERR_OUTPUT_TOO_SMALL;
        res.workspace_peak_bytes = prog.arena.peak;
        sh_arena_rewind(&prog.arena);
        if (out_result) sh_copy(out_result, &res, sizeof(res));
        return res.status;
    }

    const uint64_t text_vaddr = ESHKOL_OS_SH_ELF_TEXT_VADDR;
    const uint64_t data_vaddr = ESHKOL_OS_SH_ELF_BASE_VADDR + (uint64_t)data_off;

    sh_zero(out_buf, total_size);

    /* Elf64_Ehdr */
    out_buf[0] = 0x7Fu;
    out_buf[1] = 'E';
    out_buf[2] = 'L';
    out_buf[3] = 'F';
    out_buf[4] = 2u; /* ELFCLASS64 */
    out_buf[5] = 1u; /* ELFDATA2LSB */
    out_buf[6] = 1u; /* EV_CURRENT */
    out_buf[7] = 0u; /* ELFOSABI_NONE */
    sh_put_u16_le(out_buf + 16u, (uint16_t)SH_ELF_ET_EXEC);
    sh_put_u16_le(out_buf + 18u, e_machine);
    sh_put_u32_le(out_buf + 20u, 1u);               /* e_version */
    sh_put_u64_le(out_buf + 24u, text_vaddr);       /* e_entry */
    sh_put_u64_le(out_buf + 32u, 64ULL);            /* e_phoff */
    sh_put_u64_le(out_buf + 40u, (uint64_t)shdr_off);/* e_shoff */
    sh_put_u32_le(out_buf + 48u, 0u);               /* e_flags */
    sh_put_u16_le(out_buf + 52u, 64u);              /* e_ehsize */
    sh_put_u16_le(out_buf + 54u, 56u);              /* e_phentsize */
    sh_put_u16_le(out_buf + 56u, 2u);               /* e_phnum */
    sh_put_u16_le(out_buf + 58u, 64u);              /* e_shentsize */
    sh_put_u16_le(out_buf + 60u, 4u);               /* e_shnum */
    sh_put_u16_le(out_buf + 62u, 3u);               /* e_shstrndx */

    /* Program Header 0: .text (PT_LOAD, PF_R | PF_X ONLY) */
    sh_write_elf64_phdr(
        out_buf + 64u,
        SH_ELF_PT_LOAD,
        SH_ELF_PF_R | SH_ELF_PF_X,
        (uint64_t)text_off,
        text_vaddr,
        (uint64_t)text_size,
        (uint64_t)text_size,
        ESHKOL_OS_SH_ELF_PAGE_SIZE);

    /* Program Header 1: .data (PT_LOAD, PF_R | PF_W ONLY) */
    sh_write_elf64_phdr(
        out_buf + 120u,
        SH_ELF_PT_LOAD,
        SH_ELF_PF_R | SH_ELF_PF_W,
        (uint64_t)data_off,
        data_vaddr,
        (uint64_t)data_size,
        (uint64_t)data_size,
        ESHKOL_OS_SH_ELF_PAGE_SIZE);

    /* Payload sections */
    sh_copy(out_buf + text_off, nc.text, text_size);
    sh_copy(out_buf + data_off, data_payload, data_size);
    sh_copy(out_buf + shstr_off, shstrtab, shstrtab_len);

    /* Section Header Table */
    sh_write_elf64_shdr(out_buf + shdr_off + 0u * 64u, 0u, SH_ELF_SHT_NULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL);
    sh_write_elf64_shdr(out_buf + shdr_off + 1u * 64u, 1u, SH_ELF_SHT_PROGBITS,
                        SH_ELF_SHF_ALLOC | SH_ELF_SHF_EXECINSTR,
                        text_vaddr, (uint64_t)text_off, (uint64_t)text_size, 16ULL);
    sh_write_elf64_shdr(out_buf + shdr_off + 2u * 64u, 7u, SH_ELF_SHT_PROGBITS,
                        SH_ELF_SHF_WRITE | SH_ELF_SHF_ALLOC,
                        data_vaddr, (uint64_t)data_off, (uint64_t)data_size, 8ULL);
    sh_write_elf64_shdr(out_buf + shdr_off + 3u * 64u, 13u, SH_ELF_SHT_STRTAB,
                        0ULL, 0ULL, (uint64_t)shstr_off, (uint64_t)shstrtab_len, 1ULL);

    res.status = ESHKOL_SH_OK;
    res.crc32 = sh_crc32(out_buf, total_size);
    res.bytes_written = total_size;
    res.function_count = prog.n_funcs;
    res.instruction_count = nc.instr_count;
    res.entry_vaddr = text_vaddr;
    res.text_vaddr = text_vaddr;
    res.text_bytes = (uint64_t)text_size;
    res.data_vaddr = data_vaddr;
    res.data_bytes = (uint64_t)data_size;
    res.workspace_peak_bytes = prog.arena.peak;

    sh_arena_rewind(&prog.arena);
    if (out_result) sh_copy(out_result, &res, sizeof(res));
    return ESHKOL_SH_OK;
}

