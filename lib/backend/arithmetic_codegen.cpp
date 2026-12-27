/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * ArithmeticCodegen implementation
 *
 * This module implements fully polymorphic arithmetic operations that handle:
 * - Integer (exact) and floating-point (inexact) numbers
 * - Dual numbers for forward-mode automatic differentiation
 * - AD nodes for reverse-mode automatic differentiation (computational graphs)
 * - Vectors and tensors for element-wise operations
 */

#include "arithmetic_codegen_internal.h"
#include "../core/taylor_opcodes.h"
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/backend/libm_codegen.h>
#include <eshkol/eshkol.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <llvm/IR/Intrinsics.h>
#include <llvm/Config/llvm-config.h>
#include <eshkol/logger.h>
#include <eshkol/core/i128_runtime.h>
#include <cstdio>
#include <cstdint>

// LLVM VERSION COMPATIBILITY
#if LLVM_VERSION_MAJOR >= 21
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getDeclaration(mod, id, types)
#endif

namespace eshkol {

// Helper: Get the calling thread's current allocation arena.
/**
 * @brief Calls the runtime's thread-local current-arena accessor.
 *
 * @param ctx Codegen context providing the IR builder and module.
 * @return The loaded `arena_t*` value, or nullptr if `__global_arena` has not
 *         been declared in the module.
 */
namespace arith_detail {
llvm::Value* getArenaPtr(CodegenContext& ctx) {
    // SW-164: the CURRENT allocation arena, which is not the same thing as the
    // `__global_arena` module global this used to load.
    //
    // `__global_arena` is the shared current-arena SLOT. `with-region` hijacks
    // it when it is safe to, but the ESH-0214e per-iteration loop nursery
    // redirects the THREAD-LOCAL memory context (eshkol_region_enter /
    // eshkol_memctx_current, OALR Phase A / ADR-0001) without touching the
    // slot. So every allocation this file emitted -- the whole exact numeric
    // tower: bignum overflow promotion, rational construction, and all their
    // intermediates -- landed OUTSIDE the nursery, in an arena the loop's
    // per-iteration reset never reclaims.
    //
    // Routing through eshkol_current_arena() -- the accessor the main codegen
    // uses (llvm_codegen.cpp getArenaPtr) -- puts the numeric tower in the same
    // allocation domain as every other loop temporary, which is the point of
    // having one.
    llvm::FunctionType* type = llvm::FunctionType::get(ctx.ptrType(), {}, false);
    llvm::FunctionCallee accessor = ctx.module().getOrInsertFunction(
        "eshkol_current_arena", type);
    return ctx.builder().CreateCall(accessor);
}
} // namespace arith_detail
using arith_detail::getArenaPtr;

// Helper: Get or declare eshkol_bignum_from_overflow(arena, a, b, op)
/**
 * @brief Gets or declares the `eshkol_bignum_from_overflow(arena, a, b, op)` runtime function.
 *
 * @param ctx Codegen context providing the module to declare into.
 * @return The declared/found LLVM function, returning `eshkol_bignum_t*`.
 */
static llvm::Function* getBignumFromOverflowFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_bignum_from_overflow");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.ptrType(),  // returns eshkol_bignum_t*
            {ctx.ptrType(),     // arena_t* arena
             ctx.int64Type(),   // int64_t a
             ctx.int64Type(),   // int64_t b
             ctx.int32Type()},  // int op (0=add, 1=sub, 2=mul)
            false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage,
            "eshkol_bignum_from_overflow", &ctx.module());
    }
    return func;
}

// Helper: Emit bignum promotion for integer overflow
// Calls eshkol_bignum_from_overflow(arena, left, right, op) and packs as HEAP_PTR
/**
 * @brief Promotes an overflowed int64 add/sub/mul to an exact bignum result.
 *
 * Calls the `eshkol_bignum_from_overflow` runtime helper with the two int64
 * operands and the op code (0=add, 1=sub, 2=mul), and packs the resulting
 * `eshkol_bignum_t*` as a tagged HEAP_PTR value. If the arena pointer is not
 * available, falls back to double-precision arithmetic (with precision loss)
 * instead of bignum promotion.
 *
 * @param ctx Codegen context.
 * @param tagged Tagged-value codegen helper used to pack the result.
 * @param left_int Raw int64 left operand (already unpacked).
 * @param right_int Raw int64 right operand (already unpacked).
 * @param op_code Operation code: 0=add, 1=sub, 2=mul.
 * @return Tagged value holding either the bignum (HEAP_PTR) or double result.
 */
namespace arith_detail {
llvm::Value* emitBignumPromotion(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                         llvm::Value* left_int, llvm::Value* right_int,
                                         int op_code) {
    llvm::Value* arena_ptr = getArenaPtr(ctx);
    if (!arena_ptr) {
        // Fallback: promote to double if arena not available
        eshkol_debug("bignum overflow: falling back to double (precision loss)");
        llvm::Value* l = ctx.builder().CreateSIToFP(left_int, ctx.doubleType());
        llvm::Value* r = ctx.builder().CreateSIToFP(right_int, ctx.doubleType());
        llvm::Value* result;
        switch (op_code) {
            case 0: result = ctx.builder().CreateFAdd(l, r); break;
            case 1: result = ctx.builder().CreateFSub(l, r); break;
            case 2: result = ctx.builder().CreateFMul(l, r); break;
            default: result = ctx.builder().CreateFAdd(l, r); break;
        }
        return tagged.packDouble(result);
    }
    llvm::Function* bignum_func = getBignumFromOverflowFunc(ctx);
    llvm::Value* bignum_ptr = ctx.builder().CreateCall(bignum_func, {
        arena_ptr, left_int, right_int,
        llvm::ConstantInt::get(ctx.int32Type(), op_code)
    }, "bignum_result");
    // Pack as tagged value: type = ESHKOL_VALUE_HEAP_PTR (8)
    return tagged.packPtr(bignum_ptr, ESHKOL_VALUE_HEAP_PTR);
}
} // namespace arith_detail
using arith_detail::emitBignumPromotion;

/**
 * @brief Constructs the arithmetic codegen facade over its collaborating codegen modules.
 *
 * @param ctx Shared codegen context (IR builder, module, type helpers).
 * @param tagged Tagged-value pack/unpack helper.
 * @param tensor Vector/tensor codegen helper used for elementwise arithmetic.
 * @param autodiff Forward- and reverse-mode automatic differentiation codegen helper.
 * @param complex Complex-number codegen helper.
 */
ArithmeticCodegen::ArithmeticCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                     TensorCodegen& tensor, AutodiffCodegen& autodiff,
                                     ComplexCodegen& complex)
    : ctx_(ctx)
    , tagged_(tagged)
    , tensor_(tensor)
    , autodiff_(autodiff)
    , complex_(complex) {
    eshkol_debug("ArithmeticCodegen initialized with all dependencies");
}

// === Helper Functions ===

/**
 * @brief The {file, line, column} triple to hand an out-lined dispatch helper.
 *
 * See the header. Constants from the codegen context's current position, or
 * the enclosing helper's own location parameters when this call is itself
 * being emitted inside one.
 */
std::array<llvm::Value*, 3> ArithmeticCodegen::currentSourceLocationArgs() {
    // Inside another out-lined helper: forward that helper's own parameters,
    // so the position of the failing site survives arbitrary nesting.
    if (ctx_.sourceLocationOverrideUsable()) {
        const auto& ov = ctx_.sourceLocationOverride();
        return {ov.file, ov.line, ov.column};
    }
    const std::string& file = ctx_.currentSourceFile();
    llvm::Value* file_str = file.empty()
        ? static_cast<llvm::Value*>(llvm::ConstantPointerNull::get(ctx_.builder().getPtrTy()))
        : ctx_.internCString(file);
    return {file_str,
            llvm::ConstantInt::get(ctx_.int32Type(), ctx_.currentSourceLine()),
            llvm::ConstantInt::get(ctx_.int32Type(), ctx_.currentSourceColumn())};
}

/**
 * @brief Out-line a binary numeric-tower dispatch body into a cached noinline helper.
 *
 * See the header for the full ESH-0103 rationale. The helper is created once
 * per `name`; the dispatch body is emitted into its entry block with the
 * builder insert point saved and restored around the emission.
 */
llvm::Function* ArithmeticCodegen::getOrEmitBinaryOutline(
    const char* name,
    const std::function<llvm::Value*(llvm::Value*, llvm::Value*)>& emitBody) {
    if (llvm::Function* existing = ctx_.module().getFunction(name)) {
        return existing;  // already generated for this module
    }

    llvm::Type* tv = ctx_.taggedValueType();
    // LE-19: the helper is emitted ONCE per module and called from every
    // site of the operator, so its error branches may not bake in a constant
    // source location -- that reported every arithmetic type error in the
    // program at whichever site emitted the helper first. The location travels
    // as three extra arguments the call site fills in from its own position.
    llvm::FunctionType* fn_type = llvm::FunctionType::get(
        tv, {tv, tv, ctx_.builder().getPtrTy(), ctx_.int32Type(), ctx_.int32Type()},
        false);
    llvm::Function* fn = llvm::Function::Create(
        fn_type, llvm::Function::InternalLinkage, name, &ctx_.module());
    // Keep the dispatch out-of-line: if the inliner folded it back into every
    // call site we would re-create the O(n^2) single-function blow-up.
    fn->addFnAttr(llvm::Attribute::NoInline);
    fn->arg_begin()[0].setName("lhs");
    fn->arg_begin()[1].setName("rhs");
    fn->arg_begin()[2].setName("src_file");
    fn->arg_begin()[3].setName("src_line");
    fn->arg_begin()[4].setName("src_col");

    // Save the caller's insertion point so we can splice the helper body in
    // without disturbing the function currently being generated.
    llvm::BasicBlock* saved_block = ctx_.builder().GetInsertBlock();
    llvm::BasicBlock::iterator saved_pt;
    if (saved_block) saved_pt = ctx_.builder().GetInsertPoint();
    // DWARF DEBUG INFO: the current debug location belongs to the caller, and
    // `fn` is a different function with no DISubprogram of its own -- emitting
    // the helper body under the caller's location both mis-scopes every
    // instruction in `fn` and, because the entry-block alloca hoists inside
    // emitBody reset the shared builder's location via
    // SetInsertPoint(BB, BB->begin()), leaves the caller with *no* location
    // afterwards. That produced "inlinable function call in a function with
    // debug info must have a !dbg location" on the first user call emitted
    // after any arithmetic operation. Save it, clear it for the helper, restore
    // it with the insertion point.
    llvm::DebugLoc saved_loc = ctx_.builder().getCurrentDebugLocation();

    llvm::BasicBlock* entry = llvm::BasicBlock::Create(ctx_.context(), "entry", fn);
    ctx_.builder().SetInsertPoint(entry);
    ctx_.builder().SetCurrentDebugLocation(llvm::DebugLoc());
    // LE-19: route every error-location emitter inside this body at the
    // helper's own parameters. Saved and restored so a nested out-lined helper
    // (one operator's dispatch emitting another's) keeps its own override.
    CodegenContext::SourceLocationOverride saved_override = ctx_.sourceLocationOverride();
    ctx_.setSourceLocationOverride(fn->getArg(2), fn->getArg(3), fn->getArg(4), fn);
    llvm::Value* result = emitBody(fn->getArg(0), fn->getArg(1));
    ctx_.builder().CreateRet(result);
    ctx_.setSourceLocationOverride(saved_override.file, saved_override.line,
                                   saved_override.column, saved_override.owner);

    // Restore the caller's insertion point.
    if (saved_block) ctx_.builder().SetInsertPoint(saved_block, saved_pt);
    ctx_.builder().SetCurrentDebugLocation(saved_loc);

    return fn;
}

/**
 * @brief Coerces a tagged operand to a dual-number value for forward-mode AD arithmetic.
 *
 * If the operand is already a dual number, unpacks and returns it as-is.
 * Otherwise converts the operand's primal value to double through
 * `eshkol_ad_seed_to_double` -- which classifies by the RUNTIME TAG and so
 * handles int64, double, bignum, exact rational and Taylor-tower operands
 * alike (intentionally lossy: a jet component is a raw double) -- and wraps it
 * in a new dual number with a zero tangent.
 *
 * @param operand Tagged Scheme value to coerce.
 * @param is_dual i1 predicate: true if `operand` is already a dual number.
 * @param is_double i1 predicate: true if `operand`'s base type is DOUBLE (unused
 *        since ESH-0410; the runtime tag decides, kept for the call signature).
 * @return An `eshkol_dual_number_t` aggregate value (primal, tangent, ...).
 */
llvm::Value* ArithmeticCodegen::convertToDual(llvm::Value* operand, llvm::Value* is_dual,
                                               llvm::Value* is_double) {
    // Create blocks for branching
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* is_dual_bb = llvm::BasicBlock::Create(ctx_.context(), "is_dual", func);
    llvm::BasicBlock* not_dual_bb = llvm::BasicBlock::Create(ctx_.context(), "not_dual", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "dual_merge", func);

    ctx_.builder().CreateCondBr(is_dual, is_dual_bb, not_dual_bb);

    // Already a dual number - unpack it
    ctx_.builder().SetInsertPoint(is_dual_bb);
    llvm::Value* dual_value = autodiff_.unpackDualFromTagged(operand);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* is_dual_exit = ctx_.builder().GetInsertBlock();

    // Not a dual number - convert to dual with zero tangent
    ctx_.builder().SetInsertPoint(not_dual_bb);
    // ESH-0410: classify by the operand's RUNTIME TAG, not by "HEAP_PTR means
    // bignum". An exact RATIONAL is HEAP-tagged too, so the old bignum-only
    // branch handed `eshkol_bignum_to_double` a rational object and the jet
    // was seeded from a fabricated number. eshkol_ad_seed_to_double
    // (lib/core/runtime_taylor.c, the single authority on this coercion)
    // converts every numeric representation Eshkol has -- int64, double,
    // bignum, rational, jet, Taylor tower -- to the double it denotes, and
    // refuses a non-numeric object instead of inventing one.
    (void)is_double;   // the runtime tag now decides; kept for the call signature
    llvm::Value* seed_slot;
    {
        llvm::IRBuilder<> eb(&func->getEntryBlock(), func->getEntryBlock().begin());
        seed_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "to_dual_seed");
    }
    ctx_.builder().CreateStore(operand, seed_slot);
    llvm::FunctionCallee seed_to_dbl = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_to_double",
        llvm::FunctionType::get(ctx_.doubleType(), {ctx_.ptrType(), ctx_.ptrType()}, false));
    llvm::Value* as_double = ctx_.builder().CreateCall(seed_to_dbl,
        {seed_slot, llvm::ConstantPointerNull::get(ctx_.ptrType())}, "to_dual_primal");

    llvm::Value* non_dual = autodiff_.createDualNumber(as_double,
        llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* not_dual_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.dualNumberType(), 2, "dual_phi");
    phi->addIncoming(dual_value, is_dual_exit);
    phi->addIncoming(non_dual, not_dual_exit);

    return phi;
}

/**
 * @brief Coerces a tagged operand to a reverse-mode AD node pointer.
 *
 * If the operand is already an AD node (CALLABLE with AD_NODE subtype),
 * unpacks and returns its pointer. Otherwise extracts the operand's numeric
 * value as a double (via extractAsDouble, which handles DOUBLE, INT64,
 * bignum, and AD-node primal extraction) and creates a new constant AD node
 * wrapping that value.
 *
 * @param operand Tagged Scheme value to coerce.
 * @param is_ad i1 predicate: true if `operand` is already an AD node.
 * @param base_type Base type tag of `operand` (unused in the current
 *        implementation; kept for symmetry with sibling conversion helpers).
 * @return Pointer to the resulting `eshkol_ad_node_t`.
 */
llvm::Value* ArithmeticCodegen::convertToADNode(llvm::Value* operand, llvm::Value* is_ad,
                                                 llvm::Value* base_type) {
    // Create blocks for branching
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* is_ad_bb = llvm::BasicBlock::Create(ctx_.context(), "is_ad", func);
    llvm::BasicBlock* not_ad_bb = llvm::BasicBlock::Create(ctx_.context(), "not_ad", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "ad_merge", func);

    ctx_.builder().CreateCondBr(is_ad, is_ad_bb, not_ad_bb);

    // Already an AD node - unpack pointer
    ctx_.builder().SetInsertPoint(is_ad_bb);
    llvm::Value* ad_ptr = tagged_.unpackPtr(operand);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* is_ad_exit = ctx_.builder().GetInsertBlock();

    // Not an AD node - create constant node from any numeric type
    // Use extractAsDouble which handles DOUBLE, INT64, HEAP_PTR(bignum), CALLABLE(AD)
    ctx_.builder().SetInsertPoint(not_ad_bb);
    // A live forward perturbation must never be coerced to an AD constant:
    // extractAsDouble intentionally reads only the primal and would silently
    // discard the tangent.  The jet-carrying rule is not available on this
    // reverse path yet, so fail closed with the shared runtime refusal.
    llvm::Function* convert_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* perturbed_bb = llvm::BasicBlock::Create(
        ctx_.context(), "ad_refuse_perturbed", convert_func);
    llvm::BasicBlock* numeric_bb = llvm::BasicBlock::Create(
        ctx_.context(), "ad_numeric_operand", convert_func);
    llvm::Value* is_dual = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    ctx_.builder().CreateCondBr(is_dual, perturbed_bb, numeric_bb);

    ctx_.builder().SetInsertPoint(perturbed_bb);
    llvm::FunctionCallee refuse = ctx_.module().getOrInsertFunction(
        "eshkol_ad_refuse_perturbed_operand",
        llvm::FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false));
    ctx_.builder().CreateCall(refuse, {ctx_.builder().CreateGlobalString("arithmetic")});
    ctx_.builder().CreateUnreachable();

    ctx_.builder().SetInsertPoint(numeric_bb);
    llvm::Value* val = extractAsDouble(operand);
    // extractAsDouble creates blocks internally, recapture exit block
    llvm::Value* ad_const = autodiff_.createADConstant(val);
    // The double field is only the fast primal cache. Preserve the original
    // tagged exact value on every constant node so the shared exact backward
    // sweep and tagged readback remain authoritative for bignums/rationals.
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::AllocaInst* exact_operand_slot;
    {
        llvm::IRBuilder<> entry_builder(&current_func->getEntryBlock(),
                                        current_func->getEntryBlock().begin());
        exact_operand_slot = entry_builder.CreateAlloca(
            ctx_.taggedValueType(), nullptr, "ad_constant_tagged");
    }
    ctx_.builder().CreateStore(operand, exact_operand_slot);
    llvm::Value* exact_arena = ctx_.builder().CreateLoad(
        ctx_.ptrType(), ctx_.globalArena());
    ctx_.builder().CreateCall(ctx_.module().getOrInsertFunction(
        "eshkol_ad_node_set_exact_value",
        llvm::FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
        {exact_arena, ad_const, exact_operand_slot});
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* not_ad_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.ptrType(), 2, "ad_phi");
    phi->addIncoming(ad_ptr, is_ad_exit);
    phi->addIncoming(ad_const, not_ad_exit);

    return phi;
}

/**
 * @brief Checks whether a tagged operand is a reverse-mode AD node.
 *
 * Safely tests for CALLABLE base type before checking the AD_NODE callable
 * subtype, avoiding a dereference of non-pointer tagged values (DOUBLE,
 * INT64, etc.) that would otherwise be misread as callable headers.
 *
 * @param operand Tagged Scheme value to test.
 * @param base_type Base type tag of `operand`.
 * @return i1: true if `operand` is CALLABLE with subtype CALLABLE_SUBTYPE_AD_NODE.
 */
llvm::Value* ArithmeticCodegen::isADNode(llvm::Value* operand, llvm::Value* base_type) {
    // Safely check if operand is an AD node (CALLABLE with CALLABLE_SUBTYPE_AD_NODE).
    // Uses branching to avoid dereferencing non-pointer values like DOUBLE/INT64.
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* is_callable_bb = llvm::BasicBlock::Create(ctx_.context(), "is_ad_callable", func);
    llvm::BasicBlock* not_callable_bb = llvm::BasicBlock::Create(ctx_.context(), "is_ad_not_callable", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "is_ad_merge", func);

    // Check if type is CALLABLE
    llvm::Value* is_callable = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    ctx_.builder().CreateCondBr(is_callable, is_callable_bb, not_callable_bb);

    // CALLABLE path: Check subtype in header
    ctx_.builder().SetInsertPoint(is_callable_bb);
    llvm::Value* is_ad_subtype = tagged_.checkCallableSubtype(operand, CALLABLE_SUBTYPE_AD_NODE);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* callable_exit = ctx_.builder().GetInsertBlock();

    // NOT CALLABLE path: Return false
    ctx_.builder().SetInsertPoint(not_callable_bb);
    llvm::Value* not_ad = llvm::ConstantInt::getFalse(ctx_.context());
    ctx_.builder().CreateBr(merge_bb);

    // Merge
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.int1Type(), 2, "is_ad_phi");
    phi->addIncoming(is_ad_subtype, callable_exit);
    phi->addIncoming(not_ad, not_callable_bb);

    return phi;
}

// === Central AD Dispatch Handlers ===

// === Complex values that carry a derivative (ADR-0025) ===

llvm::Value* ArithmeticCodegen::isDerivativeCarrier(llvm::Value* tagged) {
    auto& b = ctx_.builder();
    llvm::Value* base = tagged_.getBaseType(tagged_.getType(tagged));
    llvm::Value* is_dual = b.CreateICmpEQ(base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* is_node = b.CreateICmpEQ(base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    return b.CreateOr(b.CreateOr(is_dual, is_node), emitIsTaylorSingle(tagged), "is_derivative_carrier");
}

llvm::Value* ArithmeticCodegen::makeRectangular(llvm::Value* real, llvm::Value* imag) {
    auto& b = ctx_.builder();
    auto as_tagged = [&](llvm::Value* v) -> llvm::Value* {
        if (v->getType() == ctx_.taggedValueType()) return v;
        if (v->getType()->isDoubleTy()) return tagged_.packDouble(v);
        if (v->getType()->isIntegerTy(64)) return tagged_.packInt64(v, true);
        return tagged_.packDouble(extractAsDouble(v));
    };
    real = as_tagged(real);
    imag = as_tagged(imag);

    llvm::Value* real_carries = isDerivativeCarrier(real);
    llvm::Value* imag_carries = isDerivativeCarrier(imag);
    llvm::Value* real_primal = extractAsDouble(real);
    llvm::Value* imag_primal = extractAsDouble(imag);

    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock* carrier_bb = llvm::BasicBlock::Create(ctx_.context(), "mkrect_carrier", fn);
    llvm::BasicBlock* plain_bb = llvm::BasicBlock::Create(ctx_.context(), "mkrect_plain", fn);
    llvm::BasicBlock* join_bb = llvm::BasicBlock::Create(ctx_.context(), "mkrect_join", fn);
    b.CreateCondBr(b.CreateOr(real_carries, imag_carries), carrier_bb, plain_bb);

    // A component that carries nothing is stored as the plain double it is, so
    // a reader of the carrier never meets an exact integer or a rational here.
    b.SetInsertPoint(carrier_bb);
    llvm::Value* real_comp = b.CreateSelect(real_carries, real, tagged_.packDouble(real_primal));
    llvm::Value* imag_comp = b.CreateSelect(imag_carries, imag, tagged_.packDouble(imag_primal));
    llvm::Value* carrier = complex_.packCarrierComplex(real_primal, imag_primal, real_comp, imag_comp);
    llvm::BasicBlock* carrier_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(plain_bb);
    llvm::Value* plain = complex_.packComplexToTagged(complex_.createComplex(real_primal, imag_primal));
    llvm::BasicBlock* plain_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(join_bb);
    llvm::PHINode* out = b.CreatePHI(ctx_.taggedValueType(), 2, "mkrect");
    out->addIncoming(carrier, carrier_exit);
    out->addIncoming(plain, plain_exit);
    return out;
}

llvm::Value* ArithmeticCodegen::complexComponent(llvm::Value* value, bool imag) {
    auto& b = ctx_.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock* complex_bb = llvm::BasicBlock::Create(ctx_.context(), "comp_of_complex", fn);
    llvm::BasicBlock* real_bb = llvm::BasicBlock::Create(ctx_.context(), "comp_of_real", fn);
    llvm::BasicBlock* join_bb = llvm::BasicBlock::Create(ctx_.context(), "comp_join", fn);
    llvm::Value* is_complex = b.CreateICmpEQ(tagged_.getBaseType(tagged_.getType(value)),
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
    b.CreateCondBr(is_complex, complex_bb, real_bb);

    b.SetInsertPoint(complex_bb);
    llvm::Value* from_complex = complex_.componentTagged(value, imag);
    llvm::BasicBlock* complex_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(real_bb);
    llvm::Value* from_real = imag
        ? tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0))
        : value;
    llvm::BasicBlock* real_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(join_bb);
    llvm::PHINode* out = b.CreatePHI(ctx_.taggedValueType(), 2, imag ? "comp_imag" : "comp_real");
    out->addIncoming(from_complex, complex_exit);
    out->addIncoming(from_real, real_exit);
    return out;
}

llvm::Value* ArithmeticCodegen::withComplexCarrierDispatch(
    llvm::Value* left, llvm::Value* right, char op,
    const std::function<llvm::Value*()>& body) {
    auto& b = ctx_.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();
    auto is_complex = [&](llvm::Value* v) {
        return b.CreateICmpEQ(tagged_.getBaseType(tagged_.getType(v)),
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
    };
    llvm::BasicBlock* probe_bb = llvm::BasicBlock::Create(ctx_.context(), "cplx_carrier_probe", fn);
    llvm::BasicBlock* carrier_bb = llvm::BasicBlock::Create(ctx_.context(), "cplx_carrier_op", fn);
    llvm::BasicBlock* normal_bb = llvm::BasicBlock::Create(ctx_.context(), "cplx_carrier_none", fn);
    llvm::BasicBlock* join_bb = llvm::BasicBlock::Create(ctx_.context(), "cplx_carrier_join", fn);

    // One cheap test on the ordinary path: is either operand complex at all?
    b.CreateCondBr(b.CreateOr(is_complex(left), is_complex(right)), probe_bb, normal_bb);

    b.SetInsertPoint(probe_bb);
    llvm::Value* in_play = b.CreateOr(
        b.CreateOr(complex_.isCarrierComplex(left), complex_.isCarrierComplex(right)),
        b.CreateOr(isDerivativeCarrier(left), isDerivativeCarrier(right)));
    b.CreateCondBr(in_play, carrier_bb, normal_bb);

    // (a + bi) op (c + di), each of a, b, c, d an ordinary numeric-tower value.
    b.SetInsertPoint(carrier_bb);
    if (op == '^') {
        // expt: the code generator's formula (exact integer powers by repeated
        // multiplication, otherwise exp(b log a)); see setComplexCarrierPow().
        if (!complex_carrier_pow_) {
            eshkol_error("arithmetic: complex carrier expt has no formula installed");
            return nullptr;
        }
        llvm::Value* pow_result = complex_carrier_pow_(left, right);
        llvm::BasicBlock* pow_exit = b.GetInsertBlock();
        b.CreateBr(join_bb);
        b.SetInsertPoint(normal_bb);
        llvm::Value* normal_result = body();
        llvm::BasicBlock* normal_exit = b.GetInsertBlock();
        b.CreateBr(join_bb);
        b.SetInsertPoint(join_bb);
        llvm::PHINode* out = b.CreatePHI(ctx_.taggedValueType(), 2, "cplx_carrier_pow");
        out->addIncoming(pow_result, pow_exit);
        out->addIncoming(normal_result, normal_exit);
        return out;
    }
    llvm::Value* a = complexComponent(left, false);
    llvm::Value* bi = complexComponent(left, true);
    llvm::Value* c = complexComponent(right, false);
    llvm::Value* d = complexComponent(right, true);
    llvm::Value* re = nullptr;
    llvm::Value* im = nullptr;
    switch (op) {
        case '+': re = add(a, c); im = add(bi, d); break;
        case '-': re = sub(a, c); im = sub(bi, d); break;
        case '*': re = sub(mul(a, c), mul(bi, d)); im = add(mul(a, d), mul(bi, c)); break;
        case '/': {
            llvm::Value* den = add(mul(c, c), mul(d, d));
            re = div(add(mul(a, c), mul(bi, d)), den);
            im = div(sub(mul(bi, c), mul(a, d)), den);
            break;
        }
        default:
            eshkol_error("arithmetic: unknown complex carrier operator '%c'", op);
            return nullptr;
    }
    llvm::Value* carrier_result = makeRectangular(re, im);
    llvm::BasicBlock* carrier_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(normal_bb);
    llvm::Value* normal_result = body();
    llvm::BasicBlock* normal_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(join_bb);
    llvm::PHINode* out = b.CreatePHI(ctx_.taggedValueType(), 2, "cplx_carrier_result");
    out->addIncoming(carrier_result, carrier_exit);
    out->addIncoming(normal_result, normal_exit);
    return out;
}

/**
 * @brief Central dispatch wrapper for binary arithmetic ops that may involve reverse-mode AD nodes.
 *
 * If either operand is CALLABLE with the AD_NODE subtype, both operands are
 * coerced to AD nodes (via convertToADNode) and the operation is recorded on
 * the reverse-mode tape as a new binary AD node (autodiff_.recordADNodeBinary).
 * Otherwise, control falls through to the caller-supplied `regular_fn` lambda,
 * which implements the full int/double/bignum/rational/complex/dual/tensor
 * dispatch for the concrete operation. The two paths are merged with a PHI
 * node so callers get a single tagged-value result regardless of path.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param ad_op_type AD node opcode to record (e.g. AD_NODE_ADD) when either
 *        operand is an AD node.
 * @param regular_fn Lambda implementing the non-AD numeric-tower dispatch;
 *        invoked (and may itself create/merge basic blocks) when neither
 *        operand is an AD node.
 * @return Tagged value: the packed AD node, or `regular_fn`'s result.
 */
llvm::Value* ArithmeticCodegen::withADBinaryDispatch(
    llvm::Value* left, llvm::Value* right,
    int ad_op_type,
    std::function<llvm::Value*()> regular_fn,
    const char* tensor_op) {

    // Extract base types for both operands
    llvm::Value* left_type = tagged_.getType(left);
    llvm::Value* right_type = tagged_.getType(right);
    llvm::Value* left_base = tagged_.getBaseType(left_type);
    llvm::Value* right_base = tagged_.getBaseType(right_type);

    // Check if either operand has CALLABLE type (AD nodes are CALLABLE + subtype check)
    llvm::Value* left_is_callable = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* right_is_callable = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* any_callable = ctx_.builder().CreateOr(left_is_callable, right_is_callable);

    // ── Dense tensor AD carriers (ADR-0002 Position A) ─────────────────────
    // Classify each operand into { not an AD node, SCALAR AD node, TENSOR AD
    // node } before any routing decision.  `tensor_value` (field 6) is the
    // honest discriminator: recordADNodeTensor sets it on every dense tensor
    // node and the allocator zeroes it, so no scalar node can pass.  The
    // load is emitted only on the path where the operand is already known to
    // be an AD node, so nothing is dereferenced speculatively.
    llvm::Value* left_tensor_ad = nullptr;
    llvm::Value* right_tensor_ad = nullptr;
    llvm::Value* left_scalar_ad = nullptr;
    llvm::Value* right_scalar_ad = nullptr;
    if (tensor_op) {
        auto classify = [&](llvm::Value* value, llvm::Value* is_callable,
                            const char* name,
                            llvm::Value** out_scalar_ad) -> llvm::Value* {
            auto& b = ctx_.builder();
            llvm::Function* fn = b.GetInsertBlock()->getParent();
            llvm::BasicBlock* sub_bb = llvm::BasicBlock::Create(
                ctx_.context(), std::string(name) + "_ad_sub", fn);
            llvm::BasicBlock* tv_bb = llvm::BasicBlock::Create(
                ctx_.context(), std::string(name) + "_ad_tv", fn);
            llvm::BasicBlock* done_bb = llvm::BasicBlock::Create(
                ctx_.context(), std::string(name) + "_ad_class", fn);
            llvm::BasicBlock* entry_exit = b.GetInsertBlock();
            b.CreateCondBr(is_callable, sub_bb, done_bb);

            b.SetInsertPoint(sub_bb);
            llvm::Value* is_ad = tagged_.checkCallableSubtype(
                value, CALLABLE_SUBTYPE_AD_NODE);
            llvm::BasicBlock* sub_exit = b.GetInsertBlock();
            b.CreateCondBr(is_ad, tv_bb, done_bb);

            b.SetInsertPoint(tv_bb);
            llvm::Value* node = b.CreateIntToPtr(
                tagged_.unpackInt64(value), ctx_.ptrType());
            llvm::Value* tv = b.CreateLoad(ctx_.ptrType(),
                b.CreateStructGEP(ctx_.adNodeType(), node,
                                  TypeSystem::AD_NODE_TENSOR_VALUE_IDX));
            llvm::Value* has_tv = b.CreateICmpNE(tv,
                llvm::ConstantPointerNull::get(ctx_.ptrType()));
            // Both PHI incomings must be materialised in this predecessor.
            llvm::Value* no_tv = b.CreateNot(has_tv, "is_scalar_ad_node");
            llvm::BasicBlock* tv_exit = b.GetInsertBlock();
            b.CreateBr(done_bb);

            b.SetInsertPoint(done_bb);
            llvm::Value* false_v = llvm::ConstantInt::getFalse(ctx_.context());
            llvm::PHINode* tensor_phi = b.CreatePHI(b.getInt1Ty(), 3,
                std::string(name) + "_is_tensor_ad");
            tensor_phi->addIncoming(false_v, entry_exit);
            tensor_phi->addIncoming(false_v, sub_exit);
            tensor_phi->addIncoming(has_tv, tv_exit);
            llvm::PHINode* scalar_phi = b.CreatePHI(b.getInt1Ty(), 3,
                std::string(name) + "_is_scalar_ad");
            scalar_phi->addIncoming(false_v, entry_exit);
            scalar_phi->addIncoming(false_v, sub_exit);
            scalar_phi->addIncoming(no_tv, tv_exit);
            *out_scalar_ad = scalar_phi;
            return tensor_phi;
        };
        left_tensor_ad = classify(left, left_is_callable, "ad_bin_left",
                                  &left_scalar_ad);
        right_tensor_ad = classify(right, right_is_callable, "ad_bin_right",
                                   &right_scalar_ad);
    }

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* check_left_sub = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_check_left", func);
    llvm::BasicBlock* check_right_bb = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_check_right", func);
    llvm::BasicBlock* check_right_sub = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_check_right_sub", func);
    llvm::BasicBlock* neither_ad = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_neither", func);
    llvm::BasicBlock* ad_path = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_path", func);
    llvm::BasicBlock* regular_entry = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_regular", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "ad_bin_merge", func);

    // A dense tensor AD node is a TENSOR carrier, not a scalar: route the pair
    // to the elementwise tensor lowering, which already normalises dense-node
    // and scalarised-tensor operands into one dense op node.  Only when BOTH
    // operands are tensor-shaped (a dense carrier or a heap vector/tensor);
    // a dense node combined with a plain number keeps the established scalar
    // recording, which is exact for the one-element case it serves.
    llvm::BasicBlock* tensor_ad_path = nullptr;
    llvm::BasicBlock* tensor_ad_exit = nullptr;
    llvm::Value* tensor_ad_result = nullptr;
    if (tensor_op) {
        llvm::Value* left_heap = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* right_heap = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* any_tensor_ad = ctx_.builder().CreateOr(
            left_tensor_ad, right_tensor_ad);
        llvm::Value* no_scalar_ad = ctx_.builder().CreateNot(
            ctx_.builder().CreateOr(left_scalar_ad, right_scalar_ad));
        llvm::Value* both_tensor_shaped = ctx_.builder().CreateAnd(
            ctx_.builder().CreateOr(left_tensor_ad, left_heap),
            ctx_.builder().CreateOr(right_tensor_ad, right_heap));
        llvm::Value* route_tensor = ctx_.builder().CreateAnd(
            ctx_.builder().CreateAnd(any_tensor_ad, no_scalar_ad),
            both_tensor_shaped);
        tensor_ad_path = llvm::BasicBlock::Create(
            ctx_.context(), "ad_bin_tensor", func);
        llvm::BasicBlock* not_tensor_ad = llvm::BasicBlock::Create(
            ctx_.context(), "ad_bin_not_tensor", func);
        ctx_.builder().CreateCondBr(route_tensor, tensor_ad_path, not_tensor_ad);

        ctx_.builder().SetInsertPoint(tensor_ad_path);
        guardHeapOperandsNumeric(left, right, tensor_op);
        tensor_ad_result = tensor_.tensorArithmeticInternal(left, right, tensor_op);
        tensor_ad_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().CreateBr(merge);

        ctx_.builder().SetInsertPoint(not_tensor_ad);
    }

    // If no CALLABLE operand, skip directly to regular path
    ctx_.builder().CreateCondBr(any_callable, check_left_sub, regular_entry);

    // 2-stage subtype check: left first, then right
    ctx_.builder().SetInsertPoint(check_left_sub);
    ctx_.builder().CreateCondBr(left_is_callable,
        llvm::BasicBlock::Create(ctx_.context(), "ad_bin_left_sub", func), check_right_bb);

    // Left is CALLABLE: check AD_NODE subtype
    llvm::BasicBlock* left_sub_bb = &func->back(); // the block we just created
    ctx_.builder().SetInsertPoint(left_sub_bb);
    llvm::Value* left_is_ad = tagged_.checkCallableSubtype(left, CALLABLE_SUBTYPE_AD_NODE);
    ctx_.builder().CreateCondBr(left_is_ad, ad_path, check_right_bb);

    // Check right operand
    ctx_.builder().SetInsertPoint(check_right_bb);
    ctx_.builder().CreateCondBr(right_is_callable, check_right_sub, neither_ad);

    // Right is CALLABLE: check AD_NODE subtype
    ctx_.builder().SetInsertPoint(check_right_sub);
    llvm::Value* right_is_ad = tagged_.checkCallableSubtype(right, CALLABLE_SUBTYPE_AD_NODE);
    ctx_.builder().CreateCondBr(right_is_ad, ad_path, neither_ad);

    // Neither is AD node — fall through to regular path
    ctx_.builder().SetInsertPoint(neither_ad);
    ctx_.builder().CreateBr(regular_entry);

    // AD path: convert both operands to AD nodes, record binary op
    ctx_.builder().SetInsertPoint(ad_path);
    llvm::Value* left_ad = convertToADNode(left, left_is_callable, left_base);
    llvm::Value* right_ad = convertToADNode(right, right_is_callable, right_base);
    llvm::Value* ad_result_node = autodiff_.recordADNodeBinary(ad_op_type, left_ad, right_ad);
    llvm::Value* ad_tagged = tagged_.packCallable(ad_result_node);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* ad_exit = ctx_.builder().GetInsertBlock();

    // Regular path: execute the lambda for all non-AD code paths
    ctx_.builder().SetInsertPoint(regular_entry);
    llvm::Value* regular_result = regular_fn();
    // Lambda may have created blocks — recapture exit block
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* regular_exit = ctx_.builder().GetInsertBlock();

    // Merge AD and regular results
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(),
        tensor_ad_exit ? 3 : 2, "ad_bin_result");
    phi->addIncoming(ad_tagged, ad_exit);
    phi->addIncoming(regular_result, regular_exit);
    if (tensor_ad_exit) phi->addIncoming(tensor_ad_result, tensor_ad_exit);

    return phi;
}

/**
 * @brief Central dispatch wrapper for unary arithmetic ops that may involve reverse-mode AD nodes.
 *
 * Mirrors withADBinaryDispatch for a single operand: if the operand is a
 * CALLABLE AD node, records a unary op on the reverse-mode tape
 * (autodiff_.recordADNodeUnary); otherwise falls through to the
 * caller-supplied `regular_fn` implementing the non-AD numeric dispatch.
 *
 * @param operand Tagged operand.
 * @param ad_op_type AD node opcode to record (e.g. AD_NODE_NEG) when the
 *        operand is an AD node.
 * @param regular_fn Lambda implementing the non-AD dispatch.
 * @return Tagged value: the packed AD node, or `regular_fn`'s result.
 */
llvm::Value* ArithmeticCodegen::withADUnaryDispatch(
    llvm::Value* operand,
    int ad_op_type,
    std::function<llvm::Value*()> regular_fn) {

    // Extract base type
    llvm::Value* op_type = tagged_.getType(operand);
    llvm::Value* base = tagged_.getBaseType(op_type);

    // Check if operand has CALLABLE type
    llvm::Value* is_callable = ctx_.builder().CreateICmpEQ(base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* check_sub = llvm::BasicBlock::Create(ctx_.context(), "ad_un_check_sub", func);
    llvm::BasicBlock* ad_path = llvm::BasicBlock::Create(ctx_.context(), "ad_un_path", func);
    llvm::BasicBlock* regular_entry = llvm::BasicBlock::Create(ctx_.context(), "ad_un_regular", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "ad_un_merge", func);

    // If not CALLABLE, skip to regular path
    ctx_.builder().CreateCondBr(is_callable, check_sub, regular_entry);

    // Check AD_NODE subtype
    ctx_.builder().SetInsertPoint(check_sub);
    llvm::Value* is_ad = tagged_.checkCallableSubtype(operand, CALLABLE_SUBTYPE_AD_NODE);
    ctx_.builder().CreateCondBr(is_ad, ad_path, regular_entry);

    // AD path: unpack, record unary op, repack
    ctx_.builder().SetInsertPoint(ad_path);
    llvm::Value* ad_ptr = tagged_.unpackPtr(operand);
    llvm::Value* ad_result_node = autodiff_.recordADNodeUnary(ad_op_type, ad_ptr);
    llvm::Value* ad_tagged = tagged_.packCallable(ad_result_node);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* ad_exit = ctx_.builder().GetInsertBlock();

    // Regular path: execute the lambda for all non-AD code paths
    ctx_.builder().SetInsertPoint(regular_entry);
    llvm::Value* regular_result = regular_fn();
    // Lambda may have created blocks — recapture exit block
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* regular_exit = ctx_.builder().GetInsertBlock();

    // Merge AD and regular results
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "ad_un_result");
    phi->addIncoming(ad_tagged, ad_exit);
    phi->addIncoming(regular_result, regular_exit);

    return phi;
}

// === Complex Number Promotion Helper ===

/**
 * @brief Coerces a tagged operand to a complex-number struct value.
 *
 * If already complex, unpacks and returns the `{double, double}` struct.
 * Otherwise promotes the real/int/bignum operand to `complex(value, 0.0)`,
 * converting bignum HEAP_PTR operands via a lossy `eshkol_bignum_to_double`
 * runtime call.
 *
 * @param operand Tagged Scheme value to coerce.
 * @param is_complex i1 predicate: true if `operand` is already complex.
 * @param base_type Base type tag of `operand`.
 * @return Complex-number aggregate value `{re, im}`.
 */
llvm::Value* ArithmeticCodegen::convertToComplex(llvm::Value* operand, llvm::Value* is_complex,
                                                   llvm::Value* base_type) {
    // If already complex, unpack and return the struct {double, double}.
    // If int/double, promote to complex(value, 0.0).
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* is_complex_bb = llvm::BasicBlock::Create(ctx_.context(), "cvt_is_complex", func);
    llvm::BasicBlock* not_complex_bb = llvm::BasicBlock::Create(ctx_.context(), "cvt_not_complex", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "cvt_complex_merge", func);

    ctx_.builder().CreateCondBr(is_complex, is_complex_bb, not_complex_bb);

    // Already complex: unpack
    ctx_.builder().SetInsertPoint(is_complex_bb);
    llvm::Value* existing_complex = complex_.unpackComplexFromTagged(operand);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* is_complex_exit = ctx_.builder().GetInsertBlock();

    // Not complex: promote real/int/bignum to complex(value, 0.0)
    ctx_.builder().SetInsertPoint(not_complex_bb);
    // Check for bignum: HEAP_PTR with BIGNUM subtype → call eshkol_bignum_to_double
    llvm::Value* is_heap = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    llvm::BasicBlock* bignum_check_bb = llvm::BasicBlock::Create(ctx_.context(), "bn_to_complex_check", func);
    llvm::BasicBlock* normal_convert_bb = llvm::BasicBlock::Create(ctx_.context(), "normal_to_complex", func);
    llvm::BasicBlock* convert_merge_bb = llvm::BasicBlock::Create(ctx_.context(), "to_complex_merge", func);

    ctx_.builder().CreateCondBr(is_heap, bignum_check_bb, normal_convert_bb);

    // Bignum → double path (intentionally lossy, complex uses floating-point)
    eshkol_debug("complex: bignum->double conversion is lossy");
    ctx_.builder().SetInsertPoint(bignum_check_bb);
    llvm::Value* ptr_int = tagged_.unpackInt64(operand);
    llvm::Value* bn_ptr = ctx_.builder().CreateIntToPtr(ptr_int, llvm::PointerType::get(ctx_.context(), 0));
    llvm::FunctionType* bn_to_dbl_type = llvm::FunctionType::get(ctx_.doubleType(),
        {llvm::PointerType::get(ctx_.context(), 0)}, false);
    llvm::FunctionCallee bn_to_dbl_fn = ctx_.module().getOrInsertFunction("eshkol_bignum_to_double", bn_to_dbl_type);
    llvm::Value* bn_as_double = ctx_.builder().CreateCall(bn_to_dbl_fn, {bn_ptr});
    ctx_.builder().CreateBr(convert_merge_bb);
    llvm::BasicBlock* bn_convert_exit = ctx_.builder().GetInsertBlock();

    // Normal int/double path
    ctx_.builder().SetInsertPoint(normal_convert_bb);
    llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* normal_as_double = ctx_.builder().CreateSelect(is_double,
        tagged_.unpackDouble(operand),
        ctx_.builder().CreateSIToFP(tagged_.unpackInt64(operand), ctx_.doubleType()));
    ctx_.builder().CreateBr(convert_merge_bb);
    llvm::BasicBlock* normal_convert_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(convert_merge_bb);
    llvm::PHINode* as_double = ctx_.builder().CreatePHI(ctx_.doubleType(), 2);
    as_double->addIncoming(bn_as_double, bn_convert_exit);
    as_double->addIncoming(normal_as_double, normal_convert_exit);

    llvm::Value* zero_imag = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* promoted_complex = complex_.createComplex(as_double, zero_imag);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* not_complex_exit = ctx_.builder().GetInsertBlock();

    // Merge — result is a complex struct {double, double}, not a pointer
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.complexNumberType(), 2, "complex_phi");
    phi->addIncoming(existing_complex, is_complex_exit);
    phi->addIncoming(promoted_complex, not_complex_exit);

    return phi;
}

// === Bignum Runtime Dispatch ===

// Declare eshkol_is_bignum_tagged(const tagged_value_t*) -> bool
/**
 * @brief Gets or declares `eshkol_is_bignum_tagged(const tagged_value_t*) -> bool`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function.
 */
static llvm::Function* getIsBignumTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_is_bignum_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.int1Type(), {ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_is_bignum_tagged", &ctx.module());
    }
    return func;
}

// Declare eshkol_bignum_binary_tagged(arena, left*, right*, op, result*)
/**
 * @brief Gets or declares `eshkol_bignum_binary_tagged(arena, left*, right*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getBignumBinaryTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_bignum_binary_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(),
             ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_bignum_binary_tagged", &ctx.module());
    }
    return func;
}

// Declare eshkol_gcd_tagged(arena, left*, right*, result*)
/**
 * @brief Gets or declares `eshkol_gcd_tagged(arena, left*, right*, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getGcdTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_gcd_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_gcd_tagged", &ctx.module());
    }
    return func;
}

// Declare eshkol_bignum_compare_tagged(left*, right*, op, result*)
/**
 * @brief Gets or declares `eshkol_bignum_compare_tagged(left*, right*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getBignumCompareTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_bignum_compare_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_bignum_compare_tagged", &ctx.module());
    }
    return func;
}

// === Bignum Codegen Helpers ===

/**
 * @brief Emits a runtime check for whether either operand is a bignum.
 *
 * Stores both operands to entry-block allocas (to avoid re-allocating stack
 * space on every loop iteration when codegen'd inside a hot loop, which would
 * defeat tail-call optimization) and calls `eshkol_is_bignum_tagged` on each.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return i1: true if either operand is a bignum.
 */
llvm::Value* ArithmeticCodegen::emitIsBignumCheck(llvm::Value* left, llvm::Value* right) {
    // Alloca in entry block to avoid stack growth in loops (critical for TCO)
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_chk_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_chk_r");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Function* is_bn = getIsBignumTaggedFunc(ctx_);
    llvm::Value* l_is = ctx_.builder().CreateCall(is_bn, {left_alloca}, "l_is_bn");
    llvm::Value* r_is = ctx_.builder().CreateCall(is_bn, {right_alloca}, "r_is_bn");
    return ctx_.builder().CreateOr(l_is, r_is, "any_bn");
}

static llvm::Function* getIsI128TaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_is_i128_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.int1Type(), {ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                      "eshkol_is_i128_tagged", &ctx.module());
    }
    return func;
}

static llvm::Function* getI128BinaryTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_i128_binary_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()},
            false);
        func = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                      "eshkol_i128_binary_tagged", &ctx.module());
    }
    return func;
}

static llvm::Function* getI128NegTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_i128_neg_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                      "eshkol_i128_neg_tagged", &ctx.module());
    }
    return func;
}

static llvm::Function* getI128CompareTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_i128_compare_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()},
            false);
        func = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                      "eshkol_i128_compare_tagged", &ctx.module());
    }
    return func;
}

llvm::Value* ArithmeticCodegen::emitIsI128Check(llvm::Value* left, llvm::Value* right) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_chk_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_chk_r");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Function* is_i128 = getIsI128TaggedFunc(ctx_);
    llvm::Value* left_is = ctx_.builder().CreateCall(is_i128, {left_alloca}, "l_is_i128");
    llvm::Value* right_is = ctx_.builder().CreateCall(is_i128, {right_alloca}, "r_is_i128");
    return ctx_.builder().CreateOr(left_is, right_is, "any_i128");
}

llvm::Value* ArithmeticCodegen::emitI128BinaryCall(llvm::Value* left, llvm::Value* right,
                                                   int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    ctx_.builder().CreateCall(getI128BinaryTaggedFunc(ctx_), {
        getArenaPtr(ctx_), left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code), result_alloca});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "i128_result");
}

llvm::Value* ArithmeticCodegen::emitI128NegCall(llvm::Value* operand) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* operand_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_neg_arg");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_neg_res");
    ctx_.builder().CreateStore(operand, operand_alloca);
    ctx_.builder().CreateCall(getI128NegTaggedFunc(ctx_), {
        getArenaPtr(ctx_), operand_alloca, result_alloca});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "i128_neg_result");
}

llvm::Value* ArithmeticCodegen::emitI128CompareI1(llvm::Value* left, llvm::Value* right,
                                                  int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_cmp_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_cmp_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "i128_cmp_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    ctx_.builder().CreateCall(getI128CompareTaggedFunc(ctx_), {
        left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code), result_alloca});
    llvm::Value* result = ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "i128_cmp_result");
    return tagged_.unpackBool(result);
}

/**
 * @brief Emits a call to the bignum binary-op runtime dispatcher and loads its result.
 *
 * Stores both operands (and a result slot) to entry-block allocas, then
 * calls `eshkol_bignum_binary_tagged(arena, left*, right*, op, result*)` and
 * loads the tagged result back out.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_code Bignum binary op code (0=add, 1=sub, 2=mul, 3=div, ...).
 * @return Tagged value holding the bignum operation's result.
 */
llvm::Value* ArithmeticCodegen::emitBignumBinaryCall(llvm::Value* left, llvm::Value* right, int op_code) {
    // Alloca in entry block to avoid stack growth in loops (critical for TCO)
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Value* arena_ptr = getArenaPtr(ctx_);
    ctx_.builder().CreateCall(getBignumBinaryTaggedFunc(ctx_), {
        arena_ptr, left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code),
        result_alloca
    });
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "bn_result");
}

/**
 * @brief Emits a call to the exact GCD runtime dispatcher and loads its result.
 *
 * Handles int64 and bignum (and mixed) operands exactly; result is demoted to
 * int64 when it fits, else returned as a bignum HEAP_PTR (ESH-0124).
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return Tagged value holding gcd(|left|, |right|).
 */
llvm::Value* ArithmeticCodegen::emitGcdTaggedCall(llvm::Value* left, llvm::Value* right) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "gcd_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "gcd_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "gcd_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Value* arena_ptr = getArenaPtr(ctx_);
    ctx_.builder().CreateCall(getGcdTaggedFunc(ctx_), {
        arena_ptr, left_alloca, right_alloca, result_alloca
    });
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "gcd_result");
}

/**
 * @brief Emits a call to the bignum comparison runtime dispatcher and loads its result.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_code Comparison op code (0=lt, 1=gt, 2=eq, 3=le, 4=ge).
 * @return Tagged boolean result of the comparison.
 */
llvm::Value* ArithmeticCodegen::emitBignumCompareCall(llvm::Value* left, llvm::Value* right, int op_code) {
    // Alloca in entry block to avoid stack growth in loops (critical for TCO)
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_cmp_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_cmp_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "bn_cmp_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    ctx_.builder().CreateCall(getBignumCompareTaggedFunc(ctx_), {
        left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code),
        result_alloca
    });
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "bn_cmp_result");
}

// === Taylor-tower Runtime Dispatch (ESH-0186) ===
// Mirrors the bignum dispatch: a runtime predicate + out-param binary/unary
// kernels in lib/core/runtime_taylor.c. A Taylor tower is a HEAP_PTR with
// subtype HEAP_SUBTYPE_TAYLOR; it MUST be intercepted before the generic
// vector/tensor heap path (which would misread its storage).

// int eshkol_is_taylor_tagged(const tagged_value_t*)
/**
 * @brief Gets or declares `eshkol_is_taylor_tagged(const tagged_value_t*) -> i32`.
 *
 * A Taylor tower is a HEAP_PTR with subtype HEAP_SUBTYPE_TAYLOR and must be
 * intercepted before the generic vector/tensor heap path.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function.
 */
static llvm::Function* getIsTaylorTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_is_taylor_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.int32Type(), {ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_is_taylor_tagged", &ctx.module());
    }
    return func;
}

// void eshkol_taylor_binary_tagged(arena, left*, right*, i32 op, result*)
/**
 * @brief Gets or declares `eshkol_taylor_binary_tagged(arena, left*, right*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getTaylorBinaryTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_taylor_binary_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(),
             ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_taylor_binary_tagged", &ctx.module());
    }
    return func;
}

// void eshkol_taylor_unary_tagged(arena, in*, i32 op, result*)
/**
 * @brief Gets or declares `eshkol_taylor_unary_tagged(arena, in*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getTaylorUnaryTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_taylor_unary_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_taylor_unary_tagged", &ctx.module());
    }
    return func;
}

static llvm::Function* getTaylorOrderTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_taylor_order_tagged");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.int32Type(),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(), ctx.int32Type()}, false);
        func = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                      "eshkol_taylor_order_tagged", &ctx.module());
    }
    return func;
}

/**
 * @brief Emits a runtime check for whether either operand is a Taylor tower.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return i1: true if either operand is a Taylor tower.
 */
llvm::Value* ArithmeticCodegen::emitIsTaylorCheck(llvm::Value* left, llvm::Value* right) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* la = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_chk_l");
    llvm::Value* ra = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_chk_r");
    ctx_.builder().CreateStore(left, la);
    ctx_.builder().CreateStore(right, ra);
    llvm::Function* is_t = getIsTaylorTaggedFunc(ctx_);
    llvm::Value* l_is = ctx_.builder().CreateCall(is_t, {la}, "l_is_twr");
    llvm::Value* r_is = ctx_.builder().CreateCall(is_t, {ra}, "r_is_twr");
    llvm::Value* any = ctx_.builder().CreateOr(l_is, r_is);
    return ctx_.builder().CreateICmpNE(any, llvm::ConstantInt::get(ctx_.int32Type(), 0), "any_twr");
}

/**
 * @brief Emits a runtime check for whether a single operand is a Taylor tower.
 *
 * @param v Tagged operand to test.
 * @return i1: true if `v` is a Taylor tower.
 */
llvm::Value* ArithmeticCodegen::emitIsTaylorSingle(llvm::Value* v) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* a = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_chk1");
    ctx_.builder().CreateStore(v, a);
    llvm::Value* is_t = ctx_.builder().CreateCall(getIsTaylorTaggedFunc(ctx_), {a}, "is_twr1");
    return ctx_.builder().CreateICmpNE(is_t, llvm::ConstantInt::get(ctx_.int32Type(), 0), "is_twr1b");
}

/**
 * @brief Emits a call to the Taylor-tower binary-op runtime dispatcher and loads its result.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_code Taylor binary op code (0=add, 1=sub, 2=mul, 3=div, 4=pow, ...).
 * @return Tagged value holding the Taylor-tower operation's result.
 */
llvm::Value* ArithmeticCodegen::emitTaylorBinaryCall(llvm::Value* left, llvm::Value* right, int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* la = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_l");
    llvm::Value* ra = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_r");
    llvm::Value* res = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_res");
    ctx_.builder().CreateStore(left, la);
    ctx_.builder().CreateStore(right, ra);
    ctx_.builder().CreateCall(getTaylorBinaryTaggedFunc(ctx_), {
        getArenaPtr(ctx_), la, ra,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code), res});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), res, "twr_binres");
}

/**
 * @brief Emits a call to the Taylor-tower unary-op runtime dispatcher and loads its result.
 *
 * @param in Tagged operand.
 * @param op_code Taylor unary op code.
 * @return Tagged value holding the Taylor-tower operation's result.
 */
llvm::Value* ArithmeticCodegen::emitTaylorUnaryCall(llvm::Value* in, int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* ia = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_in");
    llvm::Value* res = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_ures");
    ctx_.builder().CreateStore(in, ia);
    ctx_.builder().CreateCall(getTaylorUnaryTaggedFunc(ctx_), {
        getArenaPtr(ctx_), ia,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code), res});
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), res, "twr_unres");
}

llvm::Value* ArithmeticCodegen::emitTaylorOrderCall(llvm::Value* left,
                                                     llvm::Value* right,
                                                     int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* la = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_ord_l");
    llvm::Value* ra = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_ord_r");
    ctx_.builder().CreateStore(left, la);
    ctx_.builder().CreateStore(right, ra);
    return ctx_.builder().CreateCall(getTaylorOrderTaggedFunc(ctx_), {
        getArenaPtr(ctx_), la, ra,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code)});
}

// === Rational Codegen Helpers ===

// Declare eshkol_is_rational_tagged_ptr(val*) -> i32
/**
 * @brief Gets or declares `eshkol_is_rational_tagged_ptr(val*) -> i32`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function.
 */
static llvm::Function* getIsRationalTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_is_rational_tagged_ptr");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getInt32Ty(ctx.context()),
            {ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_is_rational_tagged_ptr", &ctx.module());
    }
    return func;
}

// Declare eshkol_rational_binary_tagged_ptr(arena, a*, b*, op, result*)
/**
 * @brief Gets or declares `eshkol_rational_binary_tagged_ptr(arena, a*, b*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getRationalBinaryTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_rational_binary_tagged_ptr");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(),
             ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_rational_binary_tagged_ptr", &ctx.module());
    }
    return func;
}

// Declare eshkol_rational_create(arena, num, denom) -> void*
/**
 * @brief Gets or declares `eshkol_rational_create(arena, num, denom) -> void*`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function, constructing a new rational.
 */
namespace arith_detail {
llvm::Function* getRationalCreateFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_rational_create");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx.ptrType(),
            {ctx.ptrType(), ctx.int64Type(), ctx.int64Type()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_rational_create", &ctx.module());
    }
    return func;
}
} // namespace arith_detail
using arith_detail::getRationalCreateFunc;

/**
 * @brief Emits a runtime check for whether either operand is a rational number.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return i1: true if either operand is a rational.
 */
llvm::Value* ArithmeticCodegen::emitIsRationalCheck(llvm::Value* left, llvm::Value* right) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "rat_chk_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "rat_chk_r");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Function* is_rat = getIsRationalTaggedFunc(ctx_);
    llvm::Value* l_is = ctx_.builder().CreateCall(is_rat, {left_alloca}, "l_is_rat");
    llvm::Value* r_is = ctx_.builder().CreateCall(is_rat, {right_alloca}, "r_is_rat");
    llvm::Value* l_bool = ctx_.builder().CreateICmpNE(l_is, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    llvm::Value* r_bool = ctx_.builder().CreateICmpNE(r_is, llvm::ConstantInt::get(ctx_.int32Type(), 0));
    return ctx_.builder().CreateOr(l_bool, r_bool, "any_rat");
}

// Declare eshkol_rational_compare_tagged_ptr(arena, a*, b*, op, result*)
/**
 * @brief Gets or declares `eshkol_rational_compare_tagged_ptr(arena, a*, b*, op, result*)`.
 *
 * @param ctx Codegen context.
 * @return The declared/found LLVM function (void return, writes through `result*`).
 */
static llvm::Function* getRationalCompareTaggedFunc(CodegenContext& ctx) {
    llvm::Function* func = ctx.module().getFunction("eshkol_rational_compare_tagged_ptr");
    if (!func) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx.context()),
            {ctx.ptrType(), ctx.ptrType(), ctx.ptrType(),
             ctx.int32Type(), ctx.ptrType()}, false);
        func = llvm::Function::Create(fn_type,
            llvm::Function::ExternalLinkage, "eshkol_rational_compare_tagged_ptr", &ctx.module());
    }
    return func;
}

/**
 * @brief Emits a call to the rational comparison runtime dispatcher and loads its result.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_code Comparison op code.
 * @return Tagged boolean result of the comparison.
 */
llvm::Value* ArithmeticCodegen::emitRationalCompareCall(llvm::Value* left, llvm::Value* right, int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "ratcmp_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "ratcmp_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "ratcmp_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Value* arena_ptr = getArenaPtr(ctx_);
    ctx_.builder().CreateCall(getRationalCompareTaggedFunc(ctx_), {
        arena_ptr, left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code),
        result_alloca
    });
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "ratcmp_result");
}

/**
 * @brief The exact-first numeric ordering test shared by comparisons and min/max.
 *
 * SW-32: see the header for the full defect story. The short version is that
 * min/max carried their OWN abbreviated copy of this dispatch (bignum, then
 * doubles) while compare() carried the full one (bignum, rational, int64,
 * doubles). The missing rational tier made `max` return the smaller of two
 * bignum-backed rationals, disagreeing with `<` on the same pair in the same
 * program; the missing int64 tier did the same for two exact integers past
 * 2^53, where both round to one flonum. Having ONE implementation is the
 * point: a future tier can only be added in a place both callers see.
 *
 * Callers must have already peeled off dual/AD operands — those are not
 * ordered exactly and each caller propagates them differently.
 */
llvm::Value* ArithmeticCodegen::emitExactFirstOrderingI1(llvm::Value* left,
                                                         llvm::Value* right,
                                                         int op_code) {
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* bn_bb    = llvm::BasicBlock::Create(ctx_.context(), "ord_bn", func);
    llvm::BasicBlock* chk_rat  = llvm::BasicBlock::Create(ctx_.context(), "ord_chk_rat", func);
    llvm::BasicBlock* rat_bb   = llvm::BasicBlock::Create(ctx_.context(), "ord_rat", func);
    llvm::BasicBlock* chk_int  = llvm::BasicBlock::Create(ctx_.context(), "ord_chk_int", func);
    llvm::BasicBlock* int_bb   = llvm::BasicBlock::Create(ctx_.context(), "ord_int", func);
    llvm::BasicBlock* dbl_bb   = llvm::BasicBlock::Create(ctx_.context(), "ord_dbl", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "ord_merge", func);

    /* Tier 1 — either operand is a bignum. */
    llvm::Value* any_bignum = emitIsBignumCheck(left, right);
    ctx_.builder().CreateCondBr(any_bignum, bn_bb, chk_rat);

    ctx_.builder().SetInsertPoint(bn_bb);
    llvm::Value* bn_i1 = tagged_.unpackBool(emitBignumCompareCall(left, right, op_code));
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* bn_exit = ctx_.builder().GetInsertBlock();

    /* Tier 2 — either operand is an exact rational (this is the tier min/max
     * was missing; a bignum-backed rational is RATIONAL, never BIGNUM). */
    ctx_.builder().SetInsertPoint(chk_rat);
    llvm::Value* any_rational = emitIsRationalCheck(left, right);
    ctx_.builder().CreateCondBr(any_rational, rat_bb, chk_int);

    ctx_.builder().SetInsertPoint(rat_bb);
    llvm::Value* rat_i1 = tagged_.unpackBool(emitRationalCompareCall(left, right, op_code));
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* rat_exit = ctx_.builder().GetInsertBlock();

    /* Tier 3 — both operands are exact int64: compare as integers so values
     * past 2^53 stay distinguishable. */
    ctx_.builder().SetInsertPoint(chk_int);
    llvm::Value* lbase = tagged_.getBaseType(tagged_.getType(left));
    llvm::Value* rbase = tagged_.getBaseType(tagged_.getType(right));
    llvm::Value* l_is_int = ctx_.builder().CreateICmpEQ(lbase,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* r_is_int = ctx_.builder().CreateICmpEQ(rbase,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    ctx_.builder().CreateCondBr(ctx_.builder().CreateAnd(l_is_int, r_is_int), int_bb, dbl_bb);

    ctx_.builder().SetInsertPoint(int_bb);
    llvm::Value* li = tagged_.unpackInt64(left);
    llvm::Value* ri = tagged_.unpackInt64(right);
    llvm::Value* int_i1 =
        (op_code == 0) ? ctx_.builder().CreateICmpSLT(li, ri) :
        (op_code == 1) ? ctx_.builder().CreateICmpSGT(li, ri) :
        (op_code == 2) ? ctx_.builder().CreateICmpEQ(li, ri)  :
        (op_code == 3) ? ctx_.builder().CreateICmpSLE(li, ri) :
                         ctx_.builder().CreateICmpSGE(li, ri);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    /* Tier 4 — inexact fallback. */
    ctx_.builder().SetInsertPoint(dbl_bb);
    llvm::Value* ld = extractAsDouble(left);
    llvm::Value* rd = extractAsDouble(right);
    llvm::Value* dbl_i1 =
        (op_code == 0) ? ctx_.builder().CreateFCmpOLT(ld, rd) :
        (op_code == 1) ? ctx_.builder().CreateFCmpOGT(ld, rd) :
        (op_code == 2) ? ctx_.builder().CreateFCmpOEQ(ld, rd) :
        (op_code == 3) ? ctx_.builder().CreateFCmpOLE(ld, rd) :
                         ctx_.builder().CreateFCmpOGE(ld, rd);
    ctx_.builder().CreateBr(merge_bb);
    llvm::BasicBlock* dbl_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.builder().getInt1Ty(), 4, "ord_i1");
    phi->addIncoming(bn_i1,  bn_exit);
    phi->addIncoming(rat_i1, rat_exit);
    phi->addIncoming(int_i1, int_exit);
    phi->addIncoming(dbl_i1, dbl_exit);
    return phi;
}

/**
 * @brief Emits a call to the rational binary-op runtime dispatcher and loads its result.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_code Rational binary op code (0=add, 1=sub, 2=mul, 3=div, ...).
 * @return Tagged value holding the rational operation's result.
 */
llvm::Value* ArithmeticCodegen::emitRationalBinaryCall(llvm::Value* left, llvm::Value* right, int op_code) {
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    llvm::Value* left_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "rat_l");
    llvm::Value* right_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "rat_r");
    llvm::Value* result_alloca = entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, "rat_res");
    ctx_.builder().CreateStore(left, left_alloca);
    ctx_.builder().CreateStore(right, right_alloca);
    llvm::Value* arena_ptr = getArenaPtr(ctx_);
    ctx_.builder().CreateCall(getRationalBinaryTaggedFunc(ctx_), {
        arena_ptr, left_alloca, right_alloca,
        llvm::ConstantInt::get(ctx_.int32Type(), op_code),
        result_alloca
    });
    return ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca, "rat_result");
}

// Polymorphic arithmetic operations moved to lib/backend/arithmetic_codegen_ops.cpp

// === Exception Helpers ===

/**
 * @brief Raises a non-recoverable "division by zero" Scheme exception.
 *
 * Constructs an exception object via `eshkol_make_exception_with_header`
 * with type ESHKOL_EXCEPTION_DIVIDE_BY_ZERO and a fixed message, then raises
 * it via `eshkol_raise`. Does not emit an `unreachable` terminator itself --
 * callers are responsible for terminating the block (e.g. with
 * CreateUnreachable) since `eshkol_raise` is marked `doesNotReturn`.
 */
void ArithmeticCodegen::raiseDivideByZeroException() {
    // Get or declare eshkol_make_exception_with_header
    llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
    if (!make_exc_func) {
        llvm::FunctionType* make_type = llvm::FunctionType::get(
            llvm::PointerType::getUnqual(ctx_.context()),  // Returns exception pointer
            {ctx_.int32Type(),                              // Exception type
             llvm::PointerType::getUnqual(ctx_.context())}, // Message string
            false);
        make_exc_func = llvm::Function::Create(make_type,
            llvm::Function::ExternalLinkage, "eshkol_make_exception_with_header", &ctx_.module());
    }

    // Get or declare eshkol_raise
    llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
    if (!raise_func) {
        llvm::FunctionType* raise_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx_.context()),
            {llvm::PointerType::getUnqual(ctx_.context())},  // Exception pointer
            false);
        raise_func = llvm::Function::Create(raise_type,
            llvm::Function::ExternalLinkage, "eshkol_raise", &ctx_.module());
        raise_func->setDoesNotReturn();
    }

    // Create error message string
    llvm::Value* error_msg = ctx_.builder().CreateGlobalString("division by zero");

    // Create exception object: eshkol_make_exception_with_header(ESHKOL_EXCEPTION_DIVIDE_BY_ZERO, msg)
    llvm::Value* exc = ctx_.builder().CreateCall(make_exc_func, {
        llvm::ConstantInt::get(ctx_.int32Type(), ESHKOL_EXCEPTION_DIVIDE_BY_ZERO),
        error_msg
    }, "div_zero_exception");

    // Raise the exception
    ctx_.builder().CreateCall(raise_func, {exc});
}

/**
 * @brief Raises a non-recoverable generic error exception and terminates the block.
 *
 * Constructs an exception object via `eshkol_make_exception_with_header`
 * with type ESHKOL_EXCEPTION_ERROR and the given message, raises it via
 * `eshkol_raise`, and emits an `unreachable` terminator.
 *
 * @param message Error message to embed in the exception (as a global string).
 */
void ArithmeticCodegen::emitOverflowError(const char* message) {
    llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
    if (!make_exc_func) {
        llvm::FunctionType* make_type = llvm::FunctionType::get(
            llvm::PointerType::getUnqual(ctx_.context()),
            {ctx_.int32Type(), llvm::PointerType::getUnqual(ctx_.context())},
            false);
        make_exc_func = llvm::Function::Create(make_type,
            llvm::Function::ExternalLinkage, "eshkol_make_exception_with_header", &ctx_.module());
    }

    llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
    if (!raise_func) {
        llvm::FunctionType* raise_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx_.context()),
            {llvm::PointerType::getUnqual(ctx_.context())},
            false);
        raise_func = llvm::Function::Create(raise_type,
            llvm::Function::ExternalLinkage, "eshkol_raise", &ctx_.module());
        raise_func->setDoesNotReturn();
    }

    llvm::Value* error_msg = ctx_.builder().CreateGlobalString(message);
    llvm::Value* exc = ctx_.builder().CreateCall(make_exc_func, {
        llvm::ConstantInt::get(ctx_.int32Type(), ESHKOL_EXCEPTION_ERROR),
        error_msg
    }, "overflow_exception");
    ctx_.builder().CreateCall(raise_func, {exc});
    ctx_.builder().CreateUnreachable();
}

/**
 * @brief Guards that both HEAP_PTR operands of an arithmetic op are vectors or tensors.
 *
 * For each operand: if its base type is HEAP_PTR, its subtype must be VECTOR
 * or TENSOR; anything else (string, cons, symbol, etc.) raises a type error
 * via emitOperandTypeError naming the offending operand and the operator.
 * This prevents downstream vector/tensor codegen from misinterpreting an
 * arbitrary heap object's layout and segfaulting. Non-heap operands (int,
 * double, etc.) always pass.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param op_name Operator name (e.g. "+") used in the error message.
 */
void ArithmeticCodegen::guardHeapOperandsNumeric(llvm::Value* left,
                                                  llvm::Value* right,
                                                  const char* op_name) {
    // For each operand: if HEAP_PTR, subtype MUST be VECTOR or TENSOR.
    // Anything else (string, cons, symbol, fact, ...) is a type error in
    // arithmetic — catching it here prevents downstream code from treating
    // the operand as a tensor layout and segfaulting.
    llvm::Function* fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* type_err_blk = llvm::BasicBlock::Create(
        ctx_.context(), "arith_type_err", fn);
    llvm::BasicBlock* ok_blk = llvm::BasicBlock::Create(
        ctx_.context(), "arith_heap_ok", fn);

    auto is_heap = [&](llvm::Value* tv) -> llvm::Value* {
        llvm::Value* base = tagged_.getBaseType(tagged_.getType(tv));
        return ctx_.builder().CreateICmpEQ(base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    };
    auto is_numeric_heap = [&](llvm::Value* tv) -> llvm::Value* {
        return ctx_.builder().CreateOr(tagged_.isVector(tv),
                                       tagged_.isTensor(tv));
    };

    // Left check: either NOT heap, or heap-with-numeric-subtype
    llvm::Value* l_ok = ctx_.builder().CreateOr(
        ctx_.builder().CreateNot(is_heap(left)),
        is_numeric_heap(left));
    llvm::Value* r_ok = ctx_.builder().CreateOr(
        ctx_.builder().CreateNot(is_heap(right)),
        is_numeric_heap(right));
    llvm::Value* all_ok = ctx_.builder().CreateAnd(l_ok, r_ok);
    ctx_.builder().CreateCondBr(all_ok, ok_blk, type_err_blk);

    // Type error branch — non-returning. Report the concrete operand type via
    // eshkol_type_error_with_operand ("expected …, got <actual-type>") instead
    // of a generic message. Pick the offending side: the left operand if it
    // failed its check, else the right (at least one is non-numeric here).
    ctx_.builder().SetInsertPoint(type_err_blk);
    llvm::Value* arith_offending =
        ctx_.builder().CreateSelect(l_ok, right, left, "arith_offending");
    emitOperandTypeError(op_name, "number, vector, or tensor", arith_offending);
    // eshkol_type_error_with_operand raises (non-returning); keep the block
    // well-formed with an unreachable terminator.
    ctx_.builder().CreateUnreachable();

    // Continue in ok_blk
    ctx_.builder().SetInsertPoint(ok_blk);
}

/**
 * @brief Raises a "Type error in <proc>: expected <type>, got <actual>" exception.
 *
 * Records the current source location (via emitSetErrorLocation) so the
 * runtime formatter can prefix the message with "file:line:col:", then calls
 * `eshkol_type_error_with_operand(proc_name, expected_type, &offending)`.
 * The offending operand is stored to an alloca and passed by pointer,
 * because a 16-byte tagged-value struct passed by value arrives zeroed
 * across the LLVM-IR to C ABI boundary; a raw (non-tagged) LLVM value is
 * first packed as an int64 tagged value.
 *
 * @param proc_name Name of the procedure/operator reporting the error.
 * @param expected_type Human-readable description of the expected type.
 * @param offending The operand whose type did not match; may be a tagged
 *        value or a raw LLVM value (in which case it is packed as int64).
 */
void ArithmeticCodegen::emitOperandTypeError(const char* proc_name,
                                             const char* expected_type,
                                             llvm::Value* offending) {
    auto& b = ctx_.builder();
    // Record the failing expression's source location so the runtime formatter
    // can prefix the message with "file:line:col:". Covers both arithmetic and
    // comparison type errors since both route through here.
    emitSetErrorLocation();
    llvm::Function* fn = ctx_.module().getFunction("eshkol_type_error_with_operand");
    if (!fn) {
        // void eshkol_type_error_with_operand(const char*, const char*,
        //                                     const eshkol_tagged_value_t*)
        llvm::FunctionType* ft = llvm::FunctionType::get(
            b.getVoidTy(),
            {b.getPtrTy(), b.getPtrTy(), b.getPtrTy()},
            false);
        fn = llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
            "eshkol_type_error_with_operand", &ctx_.module());
    }
    // Pass the operand by pointer: a 16-byte tagged-value struct passed by
    // value arrives zeroed across the LLVM-IR → C ABI boundary (formats as
    // "null"). Store to an alloca and hand over its address.
    if (offending->getType() != ctx_.taggedValueType()) {
        offending = tagged_.packInt64(offending, true);
    }
    llvm::Value* slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "operand_err_slot");
    b.CreateStore(offending, slot);
    llvm::Value* proc = ctx_.internCString(proc_name);
    llvm::Value* exp = ctx_.internCString(expected_type);
    b.CreateCall(fn, {proc, exp, slot});
}

/**
 * @brief Propagates the current codegen source location to the runtime error reporter.
 *
 * Calls `eshkol_set_error_location(file, line, column)` with the codegen
 * context's current source position, so a subsequently raised exception can
 * be prefixed with "file:line:col:". No-op if no source line is currently
 * known (line == 0), leaving any prior location in place.
 */
void ArithmeticCodegen::emitSetErrorLocation() {
    // LE-19: inside an out-lined dispatch helper the location is a runtime
    // value supplied by the call site, never a compile-time constant.
    const bool dynamic_loc = ctx_.sourceLocationOverrideUsable();
    uint32_t line = ctx_.currentSourceLine();
    if (!dynamic_loc && line == 0) {
        return;  // No source location known — leave any prior location as-is.
    }
    uint32_t column = ctx_.currentSourceColumn();
    const std::string& file = ctx_.currentSourceFile();

    llvm::Function* set_loc_func = ctx_.module().getFunction("eshkol_set_error_location");
    if (!set_loc_func) {
        llvm::FunctionType* set_loc_type = llvm::FunctionType::get(
            ctx_.builder().getVoidTy(),
            {ctx_.builder().getPtrTy(),   // file
             ctx_.int32Type(),            // line
             ctx_.int32Type()},           // column
            false);
        set_loc_func = llvm::Function::Create(set_loc_type,
            llvm::Function::ExternalLinkage, "eshkol_set_error_location", &ctx_.module());
    }

    if (dynamic_loc) {
        const auto& ov = ctx_.sourceLocationOverride();
        ctx_.builder().CreateCall(set_loc_func, {ov.file, ov.line, ov.column});
        return;
    }

    llvm::Value* file_str = file.empty()
        ? static_cast<llvm::Value*>(llvm::ConstantPointerNull::get(ctx_.builder().getPtrTy()))
        : ctx_.internCString(file);
    ctx_.builder().CreateCall(set_loc_func, {
        file_str,
        llvm::ConstantInt::get(ctx_.int32Type(), line),
        llvm::ConstantInt::get(ctx_.int32Type(), column)});
}

/**
 * @brief Raises a non-recoverable type-error exception with a source-location-prefixed message.
 *
 * Prefixes `message` with "file:line[:col]: " (baked in at codegen time from
 * the context's current source position, when known), constructs an
 * exception object via `eshkol_make_exception_with_header` with type
 * ESHKOL_EXCEPTION_TYPE_ERROR, raises it via `eshkol_raise`, and emits an
 * `unreachable` terminator.
 *
 * @param message Error message describing the type mismatch.
 */
void ArithmeticCodegen::emitTypeError(const char* message) {
    llvm::Function* make_exc_func = ctx_.module().getFunction("eshkol_make_exception_with_header");
    if (!make_exc_func) {
        llvm::FunctionType* make_type = llvm::FunctionType::get(
            llvm::PointerType::getUnqual(ctx_.context()),
            {ctx_.int32Type(), llvm::PointerType::getUnqual(ctx_.context())},
            false);
        make_exc_func = llvm::Function::Create(make_type,
            llvm::Function::ExternalLinkage, "eshkol_make_exception_with_header", &ctx_.module());
    }

    llvm::Function* raise_func = ctx_.module().getFunction("eshkol_raise");
    if (!raise_func) {
        llvm::FunctionType* raise_type = llvm::FunctionType::get(
            llvm::Type::getVoidTy(ctx_.context()),
            {llvm::PointerType::getUnqual(ctx_.context())},
            false);
        raise_func = llvm::Function::Create(raise_type,
            llvm::Function::ExternalLinkage, "eshkol_raise", &ctx_.module());
        raise_func->setDoesNotReturn();
    }

    // Prefix the message with the failing expression's source location
    // ("file:line:col: ") when known. The location is a codegen-time
    // constant, so we bake it straight into the message global.
    std::string full_message;
    uint32_t line = ctx_.currentSourceLine();
    if (line > 0) {
        const std::string& file = ctx_.currentSourceFile();
        char prefix[320];
        uint32_t column = ctx_.currentSourceColumn();
        if (column > 0) {
            std::snprintf(prefix, sizeof(prefix), "%s:%u:%u: ",
                          file.empty() ? "<unknown>" : file.c_str(), line, column);
        } else {
            std::snprintf(prefix, sizeof(prefix), "%s:%u: ",
                          file.empty() ? "<unknown>" : file.c_str(), line);
        }
        full_message = std::string(prefix) + message;
    } else {
        full_message = message;
    }

    llvm::Value* error_msg = ctx_.builder().CreateGlobalString(full_message);
    llvm::Value* exc = ctx_.builder().CreateCall(make_exc_func, {
        llvm::ConstantInt::get(ctx_.int32Type(), ESHKOL_EXCEPTION_TYPE_ERROR),
        error_msg
    }, "type_err_exception");
    ctx_.builder().CreateCall(raise_func, {exc});
    ctx_.builder().CreateUnreachable();
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
