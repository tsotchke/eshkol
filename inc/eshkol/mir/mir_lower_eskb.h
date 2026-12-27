/*
 * mir_lower_eskb.h — Executable MIR -> Production ESKB v2 Bytecode Lowerer
 * (ADR-0067 Phase 3: Single Frontend -> Verified MIR -> VM / WASM / C11).
 *
 * Lowers verified `eshkol::mir::MirModule` (including multi-function modules,
 * recursion, O(1)-stack tail calls, float math, and dialect-explicit truthiness)
 * directly into spec-compliant ESKB v2 bytecode executed by `eskb_reader.c` +
 * `vm_run.c`. Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_MIR_LOWER_ESKB_H
#define ESHKOL_MIR_MIR_LOWER_ESKB_H

#include <eshkol/mir/mir.h>

#include <cstdint>
#include <string>
#include <vector>

namespace eshkol::mir {

struct MirEskbEmitResult {
    bool ok{false};
    std::vector<uint8_t> eskb_bytes;
    uint32_t crc32{0};
    size_t constant_count{0};
    size_t instruction_count{0};
    std::string error;
};

class MirLowerESKB {
public:
    MirEskbEmitResult emit(const MirModule& mod) const;
};

}  // namespace eshkol::mir

#endif  // ESHKOL_MIR_MIR_LOWER_ESKB_H
