/*
 * mir.h — ADR-0067 Phase 2 Executable MIR representation, verifier, and printer.
 *
 * Executable MIR sits strictly below Typed/Erased Eshkol-Core HIR and above all
 * execution tiers (ESKB VM, C11 AOT, Copy-and-Patch Baseline JIT, optional LLVM
 * -O3 plugin). Zero LLVM dependencies.
 *
 * Copyright (C) tsotchke
 * SPDX-License-Identifier: MIT
 */

#ifndef ESHKOL_MIR_MIR_H
#define ESHKOL_MIR_MIR_H

#include <eshkol/mir/mir_abi.h>

#include <cstdint>
#include <string>
#include <vector>

namespace eshkol::mir {

using MirValueId = uint32_t;
using MirBlockId = uint32_t;
using MirFunctionId = uint32_t;
using MirLocalId = uint32_t;
using MirGlobalId = uint32_t;

static constexpr MirValueId kInvalidMirValue = 0u;
static constexpr MirBlockId kInvalidMirBlock = UINT32_MAX;
static constexpr MirFunctionId kInvalidMirFunction = UINT32_MAX;

enum class MirType : uint8_t {
    Void = 0,
    Bool,
    I64,
    F64,
    Value,  /**< Generic 16-byte tagged eshkol_mir_val_t */
    Ptr,
    FnRef
};

enum class MirDialect : uint8_t {
    Scheme = 0,
    CommonLisp = 1,
    Clojure = 2
};

enum class MirAllocDomain : uint8_t {
    Region = 0,  /**< Default deterministic OALR arena */
    Shared = 1,  /**< Explicit strong/weak shared ownership */
    Managed = 2  /**< Opt-in traced heap (forbidden in no_gc functions) */
};

enum class MirOp : uint8_t {
    Invalid = 0,
    /* Constants */
    ConstUnit,
    ConstBool,
    ConstI64,
    ConstF64,
    ConstString,
    ConstSymbol,
    /* Locals, globals & representation conversions */
    Copy,
    LoadLocal,
    StoreLocal,
    LoadGlobal,
    StoreGlobal,
    Box,
    Unbox,
    /* Vectors & numeric predicates */
    VecCreate,
    VecMake,
    VecRef,
    VecRefF64,
    VecSet,
    VecLen,
    IsInt,
    IsReal,
    IsString,
    ReadLine,
    StringToNumber,
    /* OALR / Hybrid allocation domains */
    RegionEnter,
    RegionExit,
    Alloc,
    Promote,
    Release,
    /* Arithmetic & math */
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Quotient,
    Remainder,
    Neg,
    Abs,
    Min,
    Max,
    Sqrt,
    Sin,
    Cos,
    Exp,
    Log,
    /* Comparisons & dialect-explicit truthiness */
    Eq,
    Lt,
    Gt,
    Le,
    Ge,
    Not,
    Truthy,
    /* Calls & runtime/tensor boundaries */
    CallDirect,
    CallIndirect,
    RuntimeCall,
    TensorKernel,
    /* Effects / Conditions & Restarts */
    PushHandler,
    PopHandler,
    Perform,
    Resume,
    /* Safepoints & I/O */
    Safepoint,
    Print,
    Display,
    Newline,
    Exit
};

enum class MirTermKind : uint8_t {
    Unreachable = 0,
    Jump,
    Branch,
    Return,
    ReturnValues,
    TailCallDirect,
    TailCallIndirect
};

struct MirInstr {
    MirValueId result{kInvalidMirValue};
    MirOp op{MirOp::Invalid};
    MirType type{MirType::Void};
    MirDialect dialect{MirDialect::Scheme};
    MirAllocDomain alloc_domain{MirAllocDomain::Region};

    /* Immediate payloads */
    int64_t imm_i64{0};
    double imm_f64{0.0};
    bool imm_bool{false};
    MirLocalId local_slot{0};
    MirGlobalId global_slot{0};
    MirFunctionId callee_fn{kInvalidMirFunction};
    std::string symbol; /**< String/symbol literal or runtime/tensor op name */

    /* SSA operands */
    std::vector<MirValueId> operands;

    /* Source provenance */
    uint32_t source_line{0};
    uint32_t source_col{0};
};

struct MirTerminator {
    MirTermKind kind{MirTermKind::Unreachable};
    MirValueId cond{kInvalidMirValue};
    MirBlockId target_then{kInvalidMirBlock};
    MirBlockId target_else{kInvalidMirBlock};
    MirFunctionId tail_callee{kInvalidMirFunction};
    std::vector<MirValueId> values; /**< Return value(s) or tail-call args */
};

struct MirBlock {
    MirBlockId id{0};
    std::string label;
    std::vector<MirInstr> instrs;
    MirTerminator term;
};

struct MirParam {
    MirValueId value_id{kInvalidMirValue};
    std::string name;
    MirType type{MirType::I64};
};

struct MirLocal {
    MirLocalId id{0};
    std::string name;
    MirType type{MirType::I64};
};

struct MirFunction {
    MirFunctionId id{0};
    std::string name;
    MirDialect dialect{MirDialect::Scheme};
    MirType return_type{MirType::I64};
    bool is_entry{false};
    bool no_gc{true}; /**< Default true in OALR; verifier rejects Managed allocs */

    std::vector<MirParam> params;
    std::vector<MirLocal> locals;
    std::vector<MirBlock> blocks;
    MirValueId next_value_id{1};

    MirValueId fresh_value() noexcept { return next_value_id++; }

    MirLocalId add_local(const std::string& lname, MirType t) {
        MirLocalId lid = static_cast<MirLocalId>(locals.size());
        locals.push_back(MirLocal{lid, lname, t});
        return lid;
    }

    MirBlockId add_block(const std::string& label) {
        MirBlockId bid = static_cast<MirBlockId>(blocks.size());
        MirBlock blk;
        blk.id = bid;
        blk.label = label;
        blocks.push_back(std::move(blk));
        return bid;
    }
};

struct MirGlobal {
    MirGlobalId id{0};
    std::string name;
    MirType type{MirType::Value};
};

struct MirModule {
    uint32_t abi_version{ESHKOL_MIR_ABI_VERSION};
    MirFunctionId entry_function{kInvalidMirFunction};
    std::vector<MirGlobal> globals;
    std::vector<MirFunction> functions;

    MirGlobalId add_global(const std::string& gname, MirType t) {
        MirGlobalId gid = static_cast<MirGlobalId>(globals.size());
        globals.push_back(MirGlobal{gid, gname, t});
        return gid;
    }

    MirFunctionId add_function(MirFunction fn) {
        MirFunctionId fid = static_cast<MirFunctionId>(functions.size());
        fn.id = fid;
        functions.push_back(std::move(fn));
        return fid;
    }

    MirFunction* function(MirFunctionId fid) noexcept {
        if (fid >= functions.size()) return nullptr;
        return &functions[fid];
    }

    const MirFunction* function(MirFunctionId fid) const noexcept {
        if (fid >= functions.size()) return nullptr;
        return &functions[fid];
    }
};

struct MirVerifyError {
    MirFunctionId function_id{kInvalidMirFunction};
    MirBlockId block_id{kInvalidMirBlock};
    std::string message;
};

struct MirVerifyResult {
    bool ok{true};
    std::vector<MirVerifyError> errors;
};

/** Verifies all ADR-0067 Executable MIR invariants before any backend lowering. */
class MirVerifier {
public:
    MirVerifyResult verify(const MirModule& mod) const;
};

/** Pretty-print an Executable MIR module for diagnostics and golden tests. */
std::string print_mir_module(const MirModule& mod);
const char* mir_type_name(MirType t) noexcept;
const char* mir_op_name(MirOp op) noexcept;

}  // namespace eshkol::mir

#endif  // ESHKOL_MIR_MIR_H
