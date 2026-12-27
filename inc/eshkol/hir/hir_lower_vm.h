/*
 * hir_lower_vm.h — Direct Erased-HIR -> ESKB v2 VM bytecode lowerer (ADR-0004).
 *
 * Lowers the exact same verified, erased `eshkol::hir::HirModule` consumed by
 * `HirLowerLLVM` into a spec-compliant ESKB v2 binary container (16-byte header,
 * CRC-32 checksum, CONST + CODE sections) for the Eshkol bytecode VM.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_HIR_HIR_LOWER_VM_H
#define ESHKOL_HIR_HIR_LOWER_VM_H

#include <eshkol/hir/hir.h>

#include <cstdint>
#include <string>
#include <vector>

namespace eshkol::hir {

struct HirLowerVMResult {
    bool ok{false};
    std::vector<uint8_t> eskb_bytes;
    uint32_t crc32{0};
    size_t constant_count{0};
    size_t instruction_count{0};
    std::string error;
};

class HirLowerVM {
public:
    HirLowerVMResult lower_to_eskb(const HirModule& erased_mod,
                                   bool allow_unerased = false) const;
};

}  // namespace eshkol::hir

#endif  // ESHKOL_HIR_HIR_LOWER_VM_H
