/*
 * mir_lower_c11.h — Executable MIR -> Portable ISO C11 AOT Native Backend
 * (ADR-0067 Phase 4).
 *
 * Emits self-contained, zero-LLVM ISO C11 with specialized unboxed workers,
 * packed dynamic entrypoints, loop-lowered self-tail-calls, and trampoline
 * mutual tail-call support. Compilable with any C11 compiler (cc/clang/gcc/msvc).
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_MIR_LOWER_C11_H
#define ESHKOL_MIR_MIR_LOWER_C11_H

#include <eshkol/mir/mir.h>

#include <string>

namespace eshkol::mir {

struct MirC11EmitOptions {
    bool emit_main{true};
    bool print_entry_result{true};
    bool include_line_comments{false};
};

struct MirC11EmitResult {
    bool ok{false};
    std::string c_source;
    std::string error;
};

class MirLowerC11 {
public:
    MirC11EmitResult emit(const MirModule& mod,
                          const MirC11EmitOptions& opts = {}) const;
};

}  // namespace eshkol::mir

#endif  // ESHKOL_MIR_MIR_LOWER_C11_H
