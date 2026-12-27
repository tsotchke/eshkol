#!/usr/bin/env bash
#
# run_qemu_k1_k2_k3_boot.sh — Cross-compile K1+K2+K3 microkernel libraries +
# qemu_k1_k2_k3_boot.c for riscv64-unknown-elf, link with qemu-virt-riscv
# board.c/link.ld when ld.lld is available, and boot under qemu-system-riscv64.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
CLANG="${CLANG:-/opt/homebrew/opt/llvm/bin/clang}"
if [ ! -x "$CLANG" ]; then CLANG="$(command -v clang)"; fi
LLD="${LLD:-$(command -v ld.lld || true)}"
QEMU="${QEMU:-$(command -v qemu-system-riscv64 || true)}"

TMPDIR="$(mktemp -d "${TMPDIR:-/tmp}/eshkol_qemu_k123.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT

RV_FLAGS=(
    --target=riscv64-unknown-elf
    -march=rv64gc -mabi=lp64d -mcmodel=medany
    -ffreestanding -fno-builtin -fno-stack-protector
    -std=c11 -Wall -Wextra -Werror -O2
    -I"$REPO_ROOT/inc"
    -I"$REPO_ROOT/lib/platform/embedded/include"
    -I"$REPO_ROOT/lib/platform/embedded/runtime"
)

echo "=== Cross-compiling K1+K2+K3 for riscv64-unknown-elf ==="
OBJS=()
for src in \
    "$REPO_ROOT/lib/kernel/k1_boot_traps.c" \
    "$REPO_ROOT/lib/kernel/arch/k1_arch_aarch64.c" \
    "$REPO_ROOT/lib/kernel/arch/k1_arch_cortex_m4.c" \
    "$REPO_ROOT/lib/kernel/arch/k1_arch_riscv32.c" \
    "$REPO_ROOT/lib/kernel/arch/k1_arch_riscv64.c" \
    "$REPO_ROOT/lib/kernel/arch/k1_arch_x86_64.c" \
    "$REPO_ROOT/lib/kernel/k2_mmu_frames.c" \
    "$REPO_ROOT/lib/kernel/k3_smp_cap_ipc.c" \
    "$REPO_ROOT/lib/platform/embedded/boards/qemu-virt-riscv/board.c" \
    "$REPO_ROOT/lib/platform/embedded/runtime/start.c" \
    "$REPO_ROOT/lib/platform/embedded/runtime/memory.c" \
    "$REPO_ROOT/tests/kernel/qemu_k1_k2_k3_boot.c"; do
    out="$TMPDIR/$(basename "$src" .c).o"
    "$CLANG" "${RV_FLAGS[@]}" -c "$src" -o "$out"
    OBJS+=("$out")
done
echo "  compiled ${#OBJS[@]} freestanding rv64gc objects cleanly"

if [ -n "$LLD" ] && [ -n "$QEMU" ]; then
    ELF="$TMPDIR/k1_k2_k3_boot.elf"
    "$LLD" -T "$REPO_ROOT/lib/platform/embedded/boards/qemu-virt-riscv/link.ld" \
        --gc-sections -o "$ELF" "${OBJS[@]}"
    echo "=== Booting $ELF under $QEMU ==="
    "$QEMU" -M virt -bios none -nographic -kernel "$ELF" | tee "$TMPDIR/uart.log"
    grep -q "PASS: qemu_k1_k2_k3_boot" "$TMPDIR/uart.log"
else
    echo "  note: ld.lld or qemu-system-riscv64 not in PATH; freestanding rv64gc object compilation verified."
fi
echo "PASS: run_qemu_k1_k2_k3_boot"
