/*
 * qemu_k1_k2_k3_boot.c — Freestanding zero-alloc K1+K2+K3 microkernel boot
 * harness (targets qemu-virt-riscv64 / host C11 smoke).
 *
 * Exercises:
 *   - K1: static IRQ ring initialization & invariant verification
 *   - K2: physical frame pool init, user frame allocation, Sv39 PTE W^X check
 *   - K3: SMP scheduler init, CDT root minting & capability derivation
 *
 * Zero heap allocation, zero libc dependency in freestanding mode.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#include <eshkol/kernel/k1_boot_traps.h>
#include <eshkol/kernel/k2_mmu_frames.h>
#include <eshkol/kernel/k3_smp_cap_ipc.h>
#include <stdint.h>

#ifdef ESHKOL_QEMU_HOST_SMOKE
#include <stdio.h>
static void boot_puts(const char* s) { fputs(s, stdout); }
#else
extern void eshkol_board_putc(uint32_t c);
static void boot_puts(const char* s) {
    while (*s) {
        eshkol_board_putc((uint32_t)(uint8_t)(*s));
        s++;
    }
}
#endif

static k1_irq_ring_t   g_k1_ring;
static k2_frame_pool_t g_k2_pool;
static k3_smp_sched_t  g_k3_sched;
static k3_cdt_t        g_k3_cdt;

int eshkol_k1_k2_k3_boot_selftest(void) {
    /* 1. K1: IRQ ring init + invariants */
    k1_irq_ring_init(&g_k1_ring);
    if (!k1_irq_ring_invariants_hold(&g_k1_ring)) {
        boot_puts("FAIL: K1 irq ring invariants\n");
        return 1;
    }

    /* 2. K2: physical frame pool + user frame alloc + Sv39 W^X check */
    if (k2_frame_pool_init(&g_k2_pool, 0x80200000ULL, 64u, 8u) != K2_OK) {
        boot_puts("FAIL: K2 frame pool init\n");
        return 2;
    }
    k2_page_frame_t uframe;
    if (k2_frame_alloc_user(&g_k2_pool, &uframe) != K2_OK) {
        boot_puts("FAIL: K2 user frame alloc\n");
        return 3;
    }
    if (!k2_frame_pool_invariants_hold(&g_k2_pool)) {
        boot_puts("FAIL: K2 frame pool invariants\n");
        return 4;
    }
    uint64_t raw_pte = 0ULL;
    if (k2_encode_pte(K2_MMU_RV64_SV39, uframe.phys_addr,
                      K2_PERM_READ | K2_PERM_WRITE | K2_PERM_USER,
                      &raw_pte) != K2_OK) {
        boot_puts("FAIL: K2 Sv39 RW PTE encode\n");
        return 5;
    }
    if (k2_validate_raw_pte(K2_MMU_RV64_SV39, raw_pte, 1u) != K2_OK) {
        boot_puts("FAIL: K2 Sv39 RW PTE validate\n");
        return 6;
    }
    /* Negative control: W^X must reject simultaneous WRITE + EXEC */
    uint64_t wx_pte = 0ULL;
    if (k2_encode_pte(K2_MMU_RV64_SV39, uframe.phys_addr,
                      K2_PERM_READ | K2_PERM_WRITE | K2_PERM_EXEC | K2_PERM_USER,
                      &wx_pte) == K2_OK &&
        k2_validate_raw_pte(K2_MMU_RV64_SV39, wx_pte, 1u) == K2_OK) {
        boot_puts("FAIL: K2 Sv39 W^X did not reject RWX\n");
        return 7;
    }

    /* 3. K3: SMP scheduler + CDT capability mint & derivation */
    if (k3_smp_sched_init(&g_k3_sched, 2u) != K3_OK) {
        boot_puts("FAIL: K3 SMP sched init\n");
        return 8;
    }
    k3_cdt_init(&g_k3_cdt);
    k3_cap_handle_t root_cap;
    if (k3_cdt_mint_root(&g_k3_cdt, 1u, 0x100u,
                         K3_RIGHT_SHM_READ | K3_RIGHT_SHM_WRITE | K3_RIGHT_DERIVE,
                         &root_cap) != K3_OK) {
        boot_puts("FAIL: K3 CDT mint root\n");
        return 9;
    }
    k3_cap_handle_t child_cap;
    if (k3_cdt_derive(&g_k3_cdt, &root_cap, 2u, K3_RIGHT_SHM_READ, &child_cap) != K3_OK) {
        boot_puts("FAIL: K3 CDT derive attenuated child\n");
        return 10;
    }

    boot_puts("PASS: qemu_k1_k2_k3_boot\n");
    return 0;
}

#ifdef ESHKOL_QEMU_HOST_SMOKE
int main(void) { return eshkol_k1_k2_k3_boot_selftest(); }
#else
int64_t eshkol_main(void) { return (int64_t)eshkol_k1_k2_k3_boot_selftest(); }
#endif
