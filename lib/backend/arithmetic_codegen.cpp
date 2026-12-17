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

#include <eshkol/backend/arithmetic_codegen.h>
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
static llvm::Value* getArenaPtr(CodegenContext& ctx) {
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
static llvm::Value* emitBignumPromotion(CodegenContext& ctx, TaggedValueCodegen& tagged,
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
static llvm::Function* getRationalCreateFunc(CodegenContext& ctx) {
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

// === Polymorphic Addition ===

/**
 * @brief Polymorphic Scheme `+`: numeric-tower dispatch for addition.
 *
 * Dispatches (in priority order) through: reverse-mode AD node recording
 * (via withADBinaryDispatch), Taylor-tower addition, bignum addition,
 * rational addition, elementwise vector/tensor addition, forward-mode dual
 * addition, complex addition, double addition, and finally int64 addition
 * with `sadd.with.overflow` overflow detection that promotes to an exact
 * bignum on overflow. Reverse-tape operands are first frozen to jets via
 * `maybeJetLiftTapeOperand` when a forward-mode derivative is live (ESH-0093).
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return Tagged value holding the sum, in the most specific applicable type.
 */
llvm::Value* ArithmeticCodegen::add(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in add (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // ESH-0103: emit the full numeric-tower dispatch once into a cached noinline
    // helper and call it, instead of inlining ~140 basic blocks per operator.
    llvm::Function* outline = getOrEmitBinaryOutline("__eshkol_arith_add",
        [this](llvm::Value* left, llvm::Value* right) -> llvm::Value* {
    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withComplexCarrierDispatch(left, right, '+', [&]() -> llvm::Value* {
    return withADBinaryDispatch(left, right, 2 /*AD_NODE_ADD*/, [&]() -> llvm::Value* {
        // Re-extract types inside lambda (handler already checked AD)
        llvm::Value* left_type = tagged_.getType(left);
        llvm::Value* right_type = tagged_.getType(right);
        llvm::Value* left_base = tagged_.getBaseType(left_type);
        llvm::Value* right_base = tagged_.getBaseType(right_type);

        // Check for vector/tensor types
        llvm::Value* any_heap = ctx_.builder().CreateOr(
            ctx_.builder().CreateICmpEQ(left_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)),
            ctx_.builder().CreateICmpEQ(right_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* bignum_path = llvm::BasicBlock::Create(ctx_.context(), "add_bignum", func);
        llvm::BasicBlock* check_heap = llvm::BasicBlock::Create(ctx_.context(), "add_check_heap", func);
        llvm::BasicBlock* vector_path = llvm::BasicBlock::Create(ctx_.context(), "add_vector", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "add_dual", func);
        llvm::BasicBlock* check_complex = llvm::BasicBlock::Create(ctx_.context(), "add_check_complex", func);
        llvm::BasicBlock* complex_path = llvm::BasicBlock::Create(ctx_.context(), "add_complex", func);
        llvm::BasicBlock* check_double = llvm::BasicBlock::Create(ctx_.context(), "add_check_double", func);
        llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "add_double", func);
        llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "add_int", func);
        llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "add_merge", func);
        llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "add_i128", func);
        llvm::BasicBlock* check_taylor = llvm::BasicBlock::Create(ctx_.context(), "add_check_taylor", func);

        // Check bignum first via safe runtime call
        // ESH-0186: intercept Taylor towers before the heap/tensor path.
        llvm::BasicBlock* add_taylor_path = llvm::BasicBlock::Create(ctx_.context(), "add_taylor", func);
        llvm::BasicBlock* add_after_taylor = llvm::BasicBlock::Create(ctx_.context(), "add_after_taylor", func);
        ctx_.builder().CreateCondBr(emitIsI128Check(left, right), i128_path, check_taylor);
        ctx_.builder().SetInsertPoint(i128_path);
        llvm::Value* i128_add_tagged = emitI128BinaryCall(left, right, 0);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(check_taylor);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), add_taylor_path, add_after_taylor);
        ctx_.builder().SetInsertPoint(add_taylor_path);
        llvm::Value* add_twr = emitTaylorBinaryCall(left, right, eshkol_taylor_binary_opcode("+"));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* add_twr_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(add_after_taylor);

        // -- AD CARRIERS ARE TESTED BEFORE THE NUMERIC TOWER (ESH-0410) -----
        // A forward-mode jet is a DIFFERENTIATION CARRIER that *contains* a
        // number; it is not a peer of the numeric-tower subtypes. Testing
        // bignum / rational / heap first let a single exact operand steal the
        // dispatch from a live jet: in `(* 1/2 s s)` the rational check matched
        // on the literal, the rational runtime call read the jet's PRIMAL and
        // dropped its tangent, and `derivative` answered a silent 0 while
        // `derivative-n` / `taylor` -- whose tower check is already hoisted
        // above for exactly this reason -- answered correctly. So the carrier
        // check belongs WITH the tower check, above the tower of number
        // representations. (`pow`, `min` and `max` already dispatch this way.)
        // docs/guide/AUTOMATIC_DIFFERENTIATION.md requires
        // `(derivative f x)` == `(derivative-n f x 1)`.
        llvm::Value* left_is_dual = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* right_is_dual = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(left_is_dual, right_is_dual);
        llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "add_check_bignum", func);
        ctx_.builder().CreateCondBr(any_dual, dual_path, check_bignum);
        ctx_.builder().SetInsertPoint(check_bignum);

        llvm::Value* any_bignum = emitIsBignumCheck(left, right);
        llvm::BasicBlock* check_rational = llvm::BasicBlock::Create(ctx_.context(), "add_check_rational", func);
        ctx_.builder().CreateCondBr(any_bignum, bignum_path, check_rational);

        // Bignum path
        ctx_.builder().SetInsertPoint(bignum_path);
        llvm::Value* bn_add_tagged = emitBignumBinaryCall(left, right, 0);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        // Check rational
        ctx_.builder().SetInsertPoint(check_rational);
        llvm::BasicBlock* rational_path = llvm::BasicBlock::Create(ctx_.context(), "add_rational", func);
        llvm::Value* any_rational = emitIsRationalCheck(left, right);
        ctx_.builder().CreateCondBr(any_rational, rational_path, check_heap);

        // Rational path
        ctx_.builder().SetInsertPoint(rational_path);
        llvm::Value* rat_add_tagged = emitRationalBinaryCall(left, right, 0);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* rational_exit = ctx_.builder().GetInsertBlock();

        // Check for vector/tensor heap pointers
        ctx_.builder().SetInsertPoint(check_heap);
        ctx_.builder().CreateCondBr(any_heap, vector_path, check_complex);

        // Vector/tensor path
        ctx_.builder().SetInsertPoint(vector_path);
        guardHeapOperandsNumeric(left, right, "+");
        llvm::Value* vec_result = tensor_.tensorArithmeticInternal(left, right, "add");
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* vector_exit = ctx_.builder().GetInsertBlock();

        // Dual (8-jet) path - reached directly from the carrier check above.
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* left_is_double = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_double = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* left_dual = convertToDual(left, left_is_dual, left_is_double);
        llvm::Value* right_dual = convertToDual(right, right_is_dual, right_is_double);
        llvm::Value* dual_result = autodiff_.dualAdd(left_dual, right_dual);
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(dual_result);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // Check for complex numbers
        ctx_.builder().SetInsertPoint(check_complex);
        llvm::Value* left_is_complex = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* right_is_complex = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* any_complex = ctx_.builder().CreateOr(left_is_complex, right_is_complex);
        ctx_.builder().CreateCondBr(any_complex, complex_path, check_double);

        // Complex number path
        ctx_.builder().SetInsertPoint(complex_path);
        llvm::Value* left_z = convertToComplex(left, left_is_complex, left_base);
        llvm::Value* right_z = convertToComplex(right, right_is_complex, right_base);
        llvm::Value* complex_sum = complex_.complexAdd(left_z, right_z);
        llvm::Value* complex_tagged = complex_.packComplexToTagged(complex_sum);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* complex_exit = ctx_.builder().GetInsertBlock();

        // Check for doubles
        ctx_.builder().SetInsertPoint(check_double);
        llvm::Value* left_is_dbl = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_dbl = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* any_double = ctx_.builder().CreateOr(left_is_dbl, right_is_dbl);
        ctx_.builder().CreateCondBr(any_double, double_path, int_path);

        // Double path
        ctx_.builder().SetInsertPoint(double_path);
        llvm::Value* left_dbl = ctx_.builder().CreateSelect(left_is_dbl,
            tagged_.unpackDouble(left),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(left), ctx_.doubleType()));
        llvm::Value* right_dbl = ctx_.builder().CreateSelect(right_is_dbl,
            tagged_.unpackDouble(right),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(right), ctx_.doubleType()));
        llvm::Value* dbl_result = ctx_.builder().CreateFAdd(left_dbl, right_dbl);
        llvm::Value* dbl_tagged = tagged_.packDouble(dbl_result);
        ctx_.builder().CreateBr(merge);

        // Integer path with overflow detection
        ctx_.builder().SetInsertPoint(int_path);
        llvm::Value* left_int = tagged_.unpackInt64(left);
        llvm::Value* right_int = tagged_.unpackInt64(right);
        llvm::Function* sadd_ovf = ESHKOL_GET_INTRINSIC(
            &ctx_.module(), llvm::Intrinsic::sadd_with_overflow, {ctx_.int64Type()});
        llvm::Value* add_ovf_result = ctx_.builder().CreateCall(sadd_ovf, {left_int, right_int});
        llvm::Value* add_int_val = ctx_.builder().CreateExtractValue(add_ovf_result, 0);
        llvm::Value* add_overflowed = ctx_.builder().CreateExtractValue(add_ovf_result, 1);

        llvm::BasicBlock* add_ok = llvm::BasicBlock::Create(ctx_.context(), "add_int_ok", func);
        llvm::BasicBlock* add_ovf_bb = llvm::BasicBlock::Create(ctx_.context(), "add_int_ovf", func);
        ctx_.builder().CreateCondBr(add_overflowed, add_ovf_bb, add_ok);

        // Overflow: promote to bignum
        ctx_.builder().SetInsertPoint(add_ovf_bb);
        llvm::Value* add_promoted_tagged = emitBignumPromotion(ctx_, tagged_, left_int, right_int, 0);
        ctx_.builder().CreateBr(merge);

        // No overflow: pack result
        ctx_.builder().SetInsertPoint(add_ok);
        llvm::Value* int_tagged = tagged_.packInt64(add_int_val, true);
        ctx_.builder().CreateBr(merge);

        // Merge all non-AD paths
        ctx_.builder().SetInsertPoint(merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 10, "add_result");
        phi->addIncoming(i128_add_tagged, i128_exit);
        phi->addIncoming(add_twr, add_twr_exit);
        phi->addIncoming(bn_add_tagged, bignum_exit);
        phi->addIncoming(rat_add_tagged, rational_exit);
        phi->addIncoming(vec_result, vector_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(complex_tagged, complex_exit);
        phi->addIncoming(dbl_tagged, double_path);
        phi->addIncoming(add_promoted_tagged, add_ovf_bb);
        phi->addIncoming(int_tagged, add_ok);

        return phi;
    }, "add");
    });
        });
    std::array<llvm::Value*, 3> src_loc = currentSourceLocationArgs();
    return ctx_.builder().CreateCall(outline,
        {left, right, src_loc[0], src_loc[1], src_loc[2]});
}

// === Polymorphic Subtraction ===

/**
 * @brief Polymorphic Scheme `-`: numeric-tower dispatch for subtraction.
 *
 * Mirrors add() with the corresponding subtraction runtime/instruction at
 * each numeric-tower stage (Taylor, bignum, rational, tensor, dual, complex,
 * double, int64-with-overflow-promotion-to-bignum via `ssub.with.overflow`).
 *
 * @param left Left tagged operand (minuend).
 * @param right Right tagged operand (subtrahend).
 * @return Tagged value holding the difference.
 */
llvm::Value* ArithmeticCodegen::sub(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in sub (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // ESH-0103: out-line the dispatch (see add()).
    llvm::Function* outline = getOrEmitBinaryOutline("__eshkol_arith_sub",
        [this](llvm::Value* left, llvm::Value* right) -> llvm::Value* {
    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withComplexCarrierDispatch(left, right, '-', [&]() -> llvm::Value* {
    return withADBinaryDispatch(left, right, 3 /*AD_NODE_SUB*/, [&]() -> llvm::Value* {
        // Re-extract types inside lambda (handler already checked AD)
        llvm::Value* left_type = tagged_.getType(left);
        llvm::Value* right_type = tagged_.getType(right);
        llvm::Value* left_base = tagged_.getBaseType(left_type);
        llvm::Value* right_base = tagged_.getBaseType(right_type);

        // Check for vector/tensor types
        llvm::Value* any_heap = ctx_.builder().CreateOr(
            ctx_.builder().CreateICmpEQ(left_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)),
            ctx_.builder().CreateICmpEQ(right_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* bignum_path = llvm::BasicBlock::Create(ctx_.context(), "sub_bignum", func);
        llvm::BasicBlock* check_heap = llvm::BasicBlock::Create(ctx_.context(), "sub_check_heap", func);
        llvm::BasicBlock* vector_path = llvm::BasicBlock::Create(ctx_.context(), "sub_vector", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "sub_dual", func);
        llvm::BasicBlock* check_complex = llvm::BasicBlock::Create(ctx_.context(), "sub_check_complex", func);
        llvm::BasicBlock* complex_path = llvm::BasicBlock::Create(ctx_.context(), "sub_complex", func);
        llvm::BasicBlock* check_double = llvm::BasicBlock::Create(ctx_.context(), "sub_check_double", func);
        llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "sub_double", func);
        llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "sub_int", func);
        llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "sub_merge", func);
        llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "sub_i128", func);
        llvm::BasicBlock* check_taylor = llvm::BasicBlock::Create(ctx_.context(), "sub_check_taylor", func);

        // Check bignum first via safe runtime call
        // ESH-0186: intercept Taylor towers before the heap/tensor path.
        llvm::BasicBlock* sub_taylor_path = llvm::BasicBlock::Create(ctx_.context(), "sub_taylor", func);
        llvm::BasicBlock* sub_after_taylor = llvm::BasicBlock::Create(ctx_.context(), "sub_after_taylor", func);
        ctx_.builder().CreateCondBr(emitIsI128Check(left, right), i128_path, check_taylor);
        ctx_.builder().SetInsertPoint(i128_path);
        llvm::Value* i128_sub_tagged = emitI128BinaryCall(left, right, 1);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(check_taylor);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), sub_taylor_path, sub_after_taylor);
        ctx_.builder().SetInsertPoint(sub_taylor_path);
        llvm::Value* sub_twr = emitTaylorBinaryCall(left, right, eshkol_taylor_binary_opcode("-"));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* sub_twr_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(sub_after_taylor);

        // -- AD CARRIERS ARE TESTED BEFORE THE NUMERIC TOWER (ESH-0410) -----
        // A forward-mode jet is a DIFFERENTIATION CARRIER that *contains* a
        // number; it is not a peer of the numeric-tower subtypes. Testing
        // bignum / rational / heap first let a single exact operand steal the
        // dispatch from a live jet: in `(* 1/2 s s)` the rational check matched
        // on the literal, the rational runtime call read the jet's PRIMAL and
        // dropped its tangent, and `derivative` answered a silent 0 while
        // `derivative-n` / `taylor` -- whose tower check is already hoisted
        // above for exactly this reason -- answered correctly. So the carrier
        // check belongs WITH the tower check, above the tower of number
        // representations. (`pow`, `min` and `max` already dispatch this way.)
        // docs/guide/AUTOMATIC_DIFFERENTIATION.md requires
        // `(derivative f x)` == `(derivative-n f x 1)`.
        llvm::Value* left_is_dual = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* right_is_dual = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(left_is_dual, right_is_dual);
        llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "sub_check_bignum", func);
        ctx_.builder().CreateCondBr(any_dual, dual_path, check_bignum);
        ctx_.builder().SetInsertPoint(check_bignum);

        llvm::Value* any_bignum = emitIsBignumCheck(left, right);
        llvm::BasicBlock* check_rational = llvm::BasicBlock::Create(ctx_.context(), "sub_check_rational", func);
        ctx_.builder().CreateCondBr(any_bignum, bignum_path, check_rational);

        // Bignum path
        ctx_.builder().SetInsertPoint(bignum_path);
        llvm::Value* bn_sub_tagged = emitBignumBinaryCall(left, right, 1);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        // Check rational
        ctx_.builder().SetInsertPoint(check_rational);
        llvm::BasicBlock* rational_path = llvm::BasicBlock::Create(ctx_.context(), "sub_rational", func);
        llvm::Value* any_rational = emitIsRationalCheck(left, right);
        ctx_.builder().CreateCondBr(any_rational, rational_path, check_heap);

        // Rational path
        ctx_.builder().SetInsertPoint(rational_path);
        llvm::Value* rat_sub_tagged = emitRationalBinaryCall(left, right, 1);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* rational_exit = ctx_.builder().GetInsertBlock();

        // Check for vector/tensor heap pointers
        ctx_.builder().SetInsertPoint(check_heap);
        ctx_.builder().CreateCondBr(any_heap, vector_path, check_complex);

        // Vector/tensor path
        ctx_.builder().SetInsertPoint(vector_path);
        guardHeapOperandsNumeric(left, right, "-");
        llvm::Value* vec_result = tensor_.tensorArithmeticInternal(left, right, "sub");
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* vector_exit = ctx_.builder().GetInsertBlock();

        // Dual (8-jet) path - reached directly from the carrier check above.
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* left_is_double = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_double = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* left_dual = convertToDual(left, left_is_dual, left_is_double);
        llvm::Value* right_dual = convertToDual(right, right_is_dual, right_is_double);
        llvm::Value* dual_result = autodiff_.dualSub(left_dual, right_dual);
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(dual_result);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // Check for complex numbers
        ctx_.builder().SetInsertPoint(check_complex);
        llvm::Value* left_is_complex = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* right_is_complex = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* any_complex = ctx_.builder().CreateOr(left_is_complex, right_is_complex);
        ctx_.builder().CreateCondBr(any_complex, complex_path, check_double);

        // Complex number path
        ctx_.builder().SetInsertPoint(complex_path);
        llvm::Value* left_z = convertToComplex(left, left_is_complex, left_base);
        llvm::Value* right_z = convertToComplex(right, right_is_complex, right_base);
        llvm::Value* complex_diff = complex_.complexSub(left_z, right_z);
        llvm::Value* complex_tagged = complex_.packComplexToTagged(complex_diff);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* complex_exit = ctx_.builder().GetInsertBlock();

        // Check for doubles
        ctx_.builder().SetInsertPoint(check_double);
        llvm::Value* left_is_dbl = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_dbl = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* any_double = ctx_.builder().CreateOr(left_is_dbl, right_is_dbl);
        ctx_.builder().CreateCondBr(any_double, double_path, int_path);

        // Double path
        ctx_.builder().SetInsertPoint(double_path);
        llvm::Value* left_dbl = ctx_.builder().CreateSelect(left_is_dbl,
            tagged_.unpackDouble(left),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(left), ctx_.doubleType()));
        llvm::Value* right_dbl = ctx_.builder().CreateSelect(right_is_dbl,
            tagged_.unpackDouble(right),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(right), ctx_.doubleType()));
        llvm::Value* dbl_result = ctx_.builder().CreateFSub(left_dbl, right_dbl);
        llvm::Value* dbl_tagged = tagged_.packDouble(dbl_result);
        ctx_.builder().CreateBr(merge);

        // Integer path with overflow detection
        ctx_.builder().SetInsertPoint(int_path);
        llvm::Value* left_int = tagged_.unpackInt64(left);
        llvm::Value* right_int = tagged_.unpackInt64(right);
        llvm::Function* ssub_ovf = ESHKOL_GET_INTRINSIC(
            &ctx_.module(), llvm::Intrinsic::ssub_with_overflow, {ctx_.int64Type()});
        llvm::Value* sub_ovf_result = ctx_.builder().CreateCall(ssub_ovf, {left_int, right_int});
        llvm::Value* sub_int_val = ctx_.builder().CreateExtractValue(sub_ovf_result, 0);
        llvm::Value* sub_overflowed = ctx_.builder().CreateExtractValue(sub_ovf_result, 1);

        llvm::BasicBlock* sub_ok = llvm::BasicBlock::Create(ctx_.context(), "sub_int_ok", func);
        llvm::BasicBlock* sub_ovf_bb = llvm::BasicBlock::Create(ctx_.context(), "sub_int_ovf", func);
        ctx_.builder().CreateCondBr(sub_overflowed, sub_ovf_bb, sub_ok);

        // Overflow: promote to bignum (exact) — R7RS requires arbitrary-precision integers
        ctx_.builder().SetInsertPoint(sub_ovf_bb);
        llvm::Value* sub_promoted_tagged = emitBignumPromotion(ctx_, tagged_, left_int, right_int, 1);
        ctx_.builder().CreateBr(merge);

        // No overflow: pack result
        ctx_.builder().SetInsertPoint(sub_ok);
        llvm::Value* int_tagged = tagged_.packInt64(sub_int_val, true);
        ctx_.builder().CreateBr(merge);

        // Merge all non-AD paths
        ctx_.builder().SetInsertPoint(merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 10, "sub_result");
        phi->addIncoming(i128_sub_tagged, i128_exit);
        phi->addIncoming(sub_twr, sub_twr_exit);
        phi->addIncoming(bn_sub_tagged, bignum_exit);
        phi->addIncoming(rat_sub_tagged, rational_exit);
        phi->addIncoming(vec_result, vector_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(complex_tagged, complex_exit);
        phi->addIncoming(dbl_tagged, double_path);
        phi->addIncoming(sub_promoted_tagged, sub_ovf_bb);
        phi->addIncoming(int_tagged, sub_ok);

        return phi;
    }, "sub");
    });
        });
    std::array<llvm::Value*, 3> src_loc = currentSourceLocationArgs();
    return ctx_.builder().CreateCall(outline,
        {left, right, src_loc[0], src_loc[1], src_loc[2]});
}

// === Polymorphic Multiplication ===

/**
 * @brief Polymorphic Scheme `*`: numeric-tower dispatch for multiplication.
 *
 * Mirrors add() with the corresponding multiplication runtime/instruction at
 * each numeric-tower stage (Taylor, bignum, rational, tensor, dual, complex,
 * double, int64-with-overflow-promotion-to-bignum via `smul.with.overflow`).
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return Tagged value holding the product.
 */
llvm::Value* ArithmeticCodegen::mul(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in mul (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // ESH-0103: out-line the dispatch (see add()).
    llvm::Function* outline = getOrEmitBinaryOutline("__eshkol_arith_mul",
        [this](llvm::Value* left, llvm::Value* right) -> llvm::Value* {
    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withComplexCarrierDispatch(left, right, '*', [&]() -> llvm::Value* {
    return withADBinaryDispatch(left, right, 4 /*AD_NODE_MUL*/, [&]() -> llvm::Value* {
        // Re-extract types inside lambda (handler already checked AD)
        llvm::Value* left_type = tagged_.getType(left);
        llvm::Value* right_type = tagged_.getType(right);
        llvm::Value* left_base = tagged_.getBaseType(left_type);
        llvm::Value* right_base = tagged_.getBaseType(right_type);

        // Check for vector/tensor types
        llvm::Value* any_heap = ctx_.builder().CreateOr(
            ctx_.builder().CreateICmpEQ(left_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)),
            ctx_.builder().CreateICmpEQ(right_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* bignum_path = llvm::BasicBlock::Create(ctx_.context(), "mul_bignum", func);
        llvm::BasicBlock* check_heap = llvm::BasicBlock::Create(ctx_.context(), "mul_check_heap", func);
        llvm::BasicBlock* vector_path = llvm::BasicBlock::Create(ctx_.context(), "mul_vector", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "mul_dual", func);
        llvm::BasicBlock* check_complex = llvm::BasicBlock::Create(ctx_.context(), "mul_check_complex", func);
        llvm::BasicBlock* complex_path = llvm::BasicBlock::Create(ctx_.context(), "mul_complex", func);
        llvm::BasicBlock* check_double = llvm::BasicBlock::Create(ctx_.context(), "mul_check_double", func);
        llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "mul_double", func);
        llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "mul_int", func);
        llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "mul_merge", func);
        llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "mul_i128", func);
        llvm::BasicBlock* check_taylor = llvm::BasicBlock::Create(ctx_.context(), "mul_check_taylor", func);

        // Check bignum first via safe runtime call
        // ESH-0186: intercept Taylor towers before the heap/tensor path.
        llvm::BasicBlock* mul_taylor_path = llvm::BasicBlock::Create(ctx_.context(), "mul_taylor", func);
        llvm::BasicBlock* mul_after_taylor = llvm::BasicBlock::Create(ctx_.context(), "mul_after_taylor", func);
        ctx_.builder().CreateCondBr(emitIsI128Check(left, right), i128_path, check_taylor);
        ctx_.builder().SetInsertPoint(i128_path);
        llvm::Value* i128_mul_tagged = emitI128BinaryCall(left, right, 2);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(check_taylor);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), mul_taylor_path, mul_after_taylor);
        ctx_.builder().SetInsertPoint(mul_taylor_path);
        llvm::Value* mul_twr = emitTaylorBinaryCall(left, right, eshkol_taylor_binary_opcode("*"));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* mul_twr_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(mul_after_taylor);

        // -- AD CARRIERS ARE TESTED BEFORE THE NUMERIC TOWER (ESH-0410) -----
        // A forward-mode jet is a DIFFERENTIATION CARRIER that *contains* a
        // number; it is not a peer of the numeric-tower subtypes. Testing
        // bignum / rational / heap first let a single exact operand steal the
        // dispatch from a live jet: in `(* 1/2 s s)` the rational check matched
        // on the literal, the rational runtime call read the jet's PRIMAL and
        // dropped its tangent, and `derivative` answered a silent 0 while
        // `derivative-n` / `taylor` -- whose tower check is already hoisted
        // above for exactly this reason -- answered correctly. So the carrier
        // check belongs WITH the tower check, above the tower of number
        // representations. (`pow`, `min` and `max` already dispatch this way.)
        // docs/guide/AUTOMATIC_DIFFERENTIATION.md requires
        // `(derivative f x)` == `(derivative-n f x 1)`.
        llvm::Value* left_is_dual = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* right_is_dual = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(left_is_dual, right_is_dual);
        llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "mul_check_bignum", func);
        ctx_.builder().CreateCondBr(any_dual, dual_path, check_bignum);
        ctx_.builder().SetInsertPoint(check_bignum);

        llvm::Value* any_bignum = emitIsBignumCheck(left, right);
        llvm::BasicBlock* check_rational = llvm::BasicBlock::Create(ctx_.context(), "mul_check_rational", func);
        ctx_.builder().CreateCondBr(any_bignum, bignum_path, check_rational);

        // Bignum path
        ctx_.builder().SetInsertPoint(bignum_path);
        llvm::Value* bn_mul_tagged = emitBignumBinaryCall(left, right, 2);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        // Check rational
        ctx_.builder().SetInsertPoint(check_rational);
        llvm::BasicBlock* rational_path = llvm::BasicBlock::Create(ctx_.context(), "mul_rational", func);
        llvm::Value* any_rational = emitIsRationalCheck(left, right);
        ctx_.builder().CreateCondBr(any_rational, rational_path, check_heap);

        // Rational path
        ctx_.builder().SetInsertPoint(rational_path);
        llvm::Value* rat_mul_tagged = emitRationalBinaryCall(left, right, 2);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* rational_exit = ctx_.builder().GetInsertBlock();

        // Check for vector/tensor heap pointers
        ctx_.builder().SetInsertPoint(check_heap);
        ctx_.builder().CreateCondBr(any_heap, vector_path, check_complex);

        // Vector/tensor path
        ctx_.builder().SetInsertPoint(vector_path);
        guardHeapOperandsNumeric(left, right, "*");
        llvm::Value* vec_result = tensor_.tensorArithmeticInternal(left, right, "mul");
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* vector_exit = ctx_.builder().GetInsertBlock();

        // Dual (8-jet) path - reached directly from the carrier check above.
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* left_is_double = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_double = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* left_dual = convertToDual(left, left_is_dual, left_is_double);
        llvm::Value* right_dual = convertToDual(right, right_is_dual, right_is_double);
        llvm::Value* dual_result = autodiff_.dualMul(left_dual, right_dual);
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(dual_result);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // Check for complex numbers
        ctx_.builder().SetInsertPoint(check_complex);
        llvm::Value* left_is_complex = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* right_is_complex = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* any_complex = ctx_.builder().CreateOr(left_is_complex, right_is_complex);
        ctx_.builder().CreateCondBr(any_complex, complex_path, check_double);

        // Complex number path
        ctx_.builder().SetInsertPoint(complex_path);
        llvm::Value* left_z = convertToComplex(left, left_is_complex, left_base);
        llvm::Value* right_z = convertToComplex(right, right_is_complex, right_base);
        llvm::Value* complex_prod = complex_.complexMul(left_z, right_z);
        llvm::Value* complex_tagged = complex_.packComplexToTagged(complex_prod);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* complex_exit = ctx_.builder().GetInsertBlock();

        // Check for doubles
        ctx_.builder().SetInsertPoint(check_double);
        llvm::Value* left_is_dbl = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_dbl = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* any_double = ctx_.builder().CreateOr(left_is_dbl, right_is_dbl);
        ctx_.builder().CreateCondBr(any_double, double_path, int_path);

        // Double path
        ctx_.builder().SetInsertPoint(double_path);
        llvm::Value* left_dbl = ctx_.builder().CreateSelect(left_is_dbl,
            tagged_.unpackDouble(left),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(left), ctx_.doubleType()));
        llvm::Value* right_dbl = ctx_.builder().CreateSelect(right_is_dbl,
            tagged_.unpackDouble(right),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(right), ctx_.doubleType()));
        llvm::Value* dbl_result = ctx_.builder().CreateFMul(left_dbl, right_dbl);
        llvm::Value* dbl_tagged = tagged_.packDouble(dbl_result);
        ctx_.builder().CreateBr(merge);

        // Integer path with overflow detection
        ctx_.builder().SetInsertPoint(int_path);
        llvm::Value* left_int = tagged_.unpackInt64(left);
        llvm::Value* right_int = tagged_.unpackInt64(right);
        llvm::Function* smul_ovf = ESHKOL_GET_INTRINSIC(
            &ctx_.module(), llvm::Intrinsic::smul_with_overflow, {ctx_.int64Type()});
        llvm::Value* mul_ovf_result = ctx_.builder().CreateCall(smul_ovf, {left_int, right_int});
        llvm::Value* mul_int_val = ctx_.builder().CreateExtractValue(mul_ovf_result, 0);
        llvm::Value* mul_overflowed = ctx_.builder().CreateExtractValue(mul_ovf_result, 1);

        llvm::BasicBlock* mul_ok = llvm::BasicBlock::Create(ctx_.context(), "mul_int_ok", func);
        llvm::BasicBlock* mul_ovf_bb = llvm::BasicBlock::Create(ctx_.context(), "mul_int_ovf", func);
        ctx_.builder().CreateCondBr(mul_overflowed, mul_ovf_bb, mul_ok);

        // Overflow: promote to bignum (exact) — R7RS requires arbitrary-precision integers
        ctx_.builder().SetInsertPoint(mul_ovf_bb);
        llvm::Value* mul_promoted_tagged = emitBignumPromotion(ctx_, tagged_, left_int, right_int, 2);
        ctx_.builder().CreateBr(merge);

        // No overflow: pack result
        ctx_.builder().SetInsertPoint(mul_ok);
        llvm::Value* int_tagged = tagged_.packInt64(mul_int_val, true);
        ctx_.builder().CreateBr(merge);

        // Merge all non-AD paths
        ctx_.builder().SetInsertPoint(merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 10, "mul_result");
        phi->addIncoming(i128_mul_tagged, i128_exit);
        phi->addIncoming(mul_twr, mul_twr_exit);
        phi->addIncoming(bn_mul_tagged, bignum_exit);
        phi->addIncoming(rat_mul_tagged, rational_exit);
        phi->addIncoming(vec_result, vector_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(complex_tagged, complex_exit);
        phi->addIncoming(dbl_tagged, double_path);
        phi->addIncoming(mul_promoted_tagged, mul_ovf_bb);
        phi->addIncoming(int_tagged, mul_ok);

        return phi;
    }, "mul");
    });
        });
    std::array<llvm::Value*, 3> src_loc = currentSourceLocationArgs();
    return ctx_.builder().CreateCall(outline,
        {left, right, src_loc[0], src_loc[1], src_loc[2]});
}

// === Polymorphic Division ===

/**
 * @brief Polymorphic Scheme `/`: numeric-tower dispatch for division.
 *
 * Mirrors add() through the Taylor/bignum/rational/tensor/dual/complex
 * stages (complex division uses Smith's formula for overflow safety), then
 * for doubles emits an IEEE-754 `fdiv` (division by zero yields +/-inf/NaN
 * per R7RS, no exception). For int64 operands, raises a divide-by-zero
 * exception on a zero divisor, guards the INT64_MIN/-1 UB case, and produces
 * an exact int64 result when the division is even or an exact rational (via
 * `eshkol_rational_create`) otherwise -- preserving R7RS exactness.
 *
 * @param left Left tagged operand (dividend).
 * @param right Right tagged operand (divisor).
 * @return Tagged value holding the quotient (int64, rational, or double).
 */
llvm::Value* ArithmeticCodegen::div(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in div (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // ESH-0103: out-line the dispatch (see add()).
    llvm::Function* outline = getOrEmitBinaryOutline("__eshkol_arith_div",
        [this](llvm::Value* left, llvm::Value* right) -> llvm::Value* {
    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withComplexCarrierDispatch(left, right, '/', [&]() -> llvm::Value* {
    return withADBinaryDispatch(left, right, 5 /*AD_NODE_DIV*/, [&]() -> llvm::Value* {
        // Re-extract types inside lambda (handler already checked AD)
        llvm::Value* left_type = tagged_.getType(left);
        llvm::Value* right_type = tagged_.getType(right);
        llvm::Value* left_base = tagged_.getBaseType(left_type);
        llvm::Value* right_base = tagged_.getBaseType(right_type);

        // Check for vector/tensor types
        llvm::Value* any_heap = ctx_.builder().CreateOr(
            ctx_.builder().CreateICmpEQ(left_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)),
            ctx_.builder().CreateICmpEQ(right_base,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR)));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* bignum_path = llvm::BasicBlock::Create(ctx_.context(), "div_bignum", func);
        llvm::BasicBlock* check_heap = llvm::BasicBlock::Create(ctx_.context(), "div_check_heap", func);
        llvm::BasicBlock* vector_path = llvm::BasicBlock::Create(ctx_.context(), "div_vector", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "div_dual", func);
        llvm::BasicBlock* check_complex = llvm::BasicBlock::Create(ctx_.context(), "div_check_complex", func);
        llvm::BasicBlock* complex_path = llvm::BasicBlock::Create(ctx_.context(), "div_complex", func);
        llvm::BasicBlock* check_double = llvm::BasicBlock::Create(ctx_.context(), "div_check_double", func);
        llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "div_double", func);
        llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "div_int", func);
        llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "div_merge", func);
        llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "div_i128", func);
        llvm::BasicBlock* check_taylor = llvm::BasicBlock::Create(ctx_.context(), "div_check_taylor", func);

        // Check bignum first via safe runtime call
        // ESH-0186: intercept Taylor towers before the heap/tensor path.
        llvm::BasicBlock* div_taylor_path = llvm::BasicBlock::Create(ctx_.context(), "div_taylor", func);
        llvm::BasicBlock* div_after_taylor = llvm::BasicBlock::Create(ctx_.context(), "div_after_taylor", func);
        ctx_.builder().CreateCondBr(emitIsI128Check(left, right), i128_path, check_taylor);
        ctx_.builder().SetInsertPoint(i128_path);
        llvm::Value* i128_div_tagged = emitI128BinaryCall(left, right, 3);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(check_taylor);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), div_taylor_path, div_after_taylor);
        ctx_.builder().SetInsertPoint(div_taylor_path);
        llvm::Value* div_twr = emitTaylorBinaryCall(left, right, eshkol_taylor_binary_opcode("/"));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* div_twr_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(div_after_taylor);

        // -- AD CARRIERS ARE TESTED BEFORE THE NUMERIC TOWER (ESH-0410) -----
        // A forward-mode jet is a DIFFERENTIATION CARRIER that *contains* a
        // number; it is not a peer of the numeric-tower subtypes. Testing
        // bignum / rational / heap first let a single exact operand steal the
        // dispatch from a live jet: in `(* 1/2 s s)` the rational check matched
        // on the literal, the rational runtime call read the jet's PRIMAL and
        // dropped its tangent, and `derivative` answered a silent 0 while
        // `derivative-n` / `taylor` -- whose tower check is already hoisted
        // above for exactly this reason -- answered correctly. So the carrier
        // check belongs WITH the tower check, above the tower of number
        // representations. (`pow`, `min` and `max` already dispatch this way.)
        // docs/guide/AUTOMATIC_DIFFERENTIATION.md requires
        // `(derivative f x)` == `(derivative-n f x 1)`.
        llvm::Value* left_is_dual = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* right_is_dual = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(left_is_dual, right_is_dual);
        llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "div_check_bignum", func);
        ctx_.builder().CreateCondBr(any_dual, dual_path, check_bignum);
        ctx_.builder().SetInsertPoint(check_bignum);

        llvm::Value* any_bignum = emitIsBignumCheck(left, right);
        llvm::BasicBlock* check_rational = llvm::BasicBlock::Create(ctx_.context(), "div_check_rational", func);
        ctx_.builder().CreateCondBr(any_bignum, bignum_path, check_rational);

        // Bignum division: runtime handles exact/inexact logic
        ctx_.builder().SetInsertPoint(bignum_path);
        llvm::Value* bn_div_tagged = emitBignumBinaryCall(left, right, 3);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        // Check rational
        ctx_.builder().SetInsertPoint(check_rational);
        llvm::BasicBlock* rational_path = llvm::BasicBlock::Create(ctx_.context(), "div_rational", func);
        llvm::Value* any_rational = emitIsRationalCheck(left, right);
        ctx_.builder().CreateCondBr(any_rational, rational_path, check_heap);

        // Rational path
        ctx_.builder().SetInsertPoint(rational_path);
        llvm::Value* rat_div_tagged = emitRationalBinaryCall(left, right, 3);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* rational_exit = ctx_.builder().GetInsertBlock();

        // Check for vector/tensor heap pointers
        ctx_.builder().SetInsertPoint(check_heap);
        ctx_.builder().CreateCondBr(any_heap, vector_path, check_complex);

        // Vector/tensor path
        ctx_.builder().SetInsertPoint(vector_path);
        guardHeapOperandsNumeric(left, right, "/");
        llvm::Value* vec_result = tensor_.tensorArithmeticInternal(left, right, "div");
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* vector_exit = ctx_.builder().GetInsertBlock();

        // Dual (8-jet) path - reached directly from the carrier check above.
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* left_is_double = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_double = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* left_dual = convertToDual(left, left_is_dual, left_is_double);
        llvm::Value* right_dual = convertToDual(right, right_is_dual, right_is_double);
        llvm::Value* dual_result = autodiff_.dualDiv(left_dual, right_dual);
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(dual_result);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // Check for complex numbers
        ctx_.builder().SetInsertPoint(check_complex);
        llvm::Value* left_is_complex = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* right_is_complex = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* any_complex = ctx_.builder().CreateOr(left_is_complex, right_is_complex);
        ctx_.builder().CreateCondBr(any_complex, complex_path, check_double);

        // Complex number path (uses Smith's formula for overflow safety)
        ctx_.builder().SetInsertPoint(complex_path);
        llvm::Value* left_z = convertToComplex(left, left_is_complex, left_base);
        llvm::Value* right_z = convertToComplex(right, right_is_complex, right_base);
        llvm::Value* complex_quot = complex_.complexDiv(left_z, right_z);
        llvm::Value* complex_tagged = complex_.packComplexToTagged(complex_quot);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* complex_exit = ctx_.builder().GetInsertBlock();

        // Check for doubles
        ctx_.builder().SetInsertPoint(check_double);
        llvm::Value* left_is_dbl = ctx_.builder().CreateICmpEQ(left_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* right_is_dbl = ctx_.builder().CreateICmpEQ(right_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* any_double = ctx_.builder().CreateOr(left_is_dbl, right_is_dbl);
        ctx_.builder().CreateCondBr(any_double, double_path, int_path);

        // Double path
        ctx_.builder().SetInsertPoint(double_path);
        llvm::Value* left_dbl = ctx_.builder().CreateSelect(left_is_dbl,
            tagged_.unpackDouble(left),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(left), ctx_.doubleType()));
        llvm::Value* right_dbl = ctx_.builder().CreateSelect(right_is_dbl,
            tagged_.unpackDouble(right),
            ctx_.builder().CreateSIToFP(tagged_.unpackInt64(right), ctx_.doubleType()));

        // IEEE 754: double division by zero produces +inf, -inf, or NaN — no exception
        // R7RS: (/ 1.0 0.0) → +inf.0, (/ -1.0 0.0) → -inf.0, (/ 0.0 0.0) → +nan.0
        llvm::Value* dbl_result = ctx_.builder().CreateFDiv(left_dbl, right_dbl, "div_dbl_result");
        llvm::Value* dbl_tagged = tagged_.packDouble(dbl_result);
        llvm::BasicBlock* dbl_exit_bb = ctx_.builder().GetInsertBlock();
        ctx_.builder().CreateBr(merge);

        // Integer path - Scheme uses exact division, promoting to double for non-exact
        ctx_.builder().SetInsertPoint(int_path);
        llvm::Value* left_int = tagged_.unpackInt64(left);
        llvm::Value* right_int = tagged_.unpackInt64(right);

        // Check for division by zero in integer path
        llvm::Value* int_is_zero = ctx_.builder().CreateICmpEQ(right_int,
            llvm::ConstantInt::get(ctx_.int64Type(), 0), "div_int_zero_check");

        llvm::BasicBlock* int_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "div_int_zero", func);
        llvm::BasicBlock* int_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "div_int_safe", func);

        ctx_.builder().CreateCondBr(int_is_zero, int_zero_bb, int_safe_bb);

        // Division by zero path - raise exception
        ctx_.builder().SetInsertPoint(int_zero_bb);
        raiseDivideByZeroException();
        ctx_.builder().CreateUnreachable();

        // Safe integer division path
        ctx_.builder().SetInsertPoint(int_safe_bb);
        /* Both SDiv and SRem of INT64_MIN by -1 are poison in LLVM.
         * Route this exact quotient to the arbitrary-precision dispatcher
         * before either instruction; its result is the exact integer 2^63. */
        {
            llvm::Value* is_min_pre = ctx_.builder().CreateICmpEQ(left_int,
                llvm::ConstantInt::get(ctx_.int64Type(), INT64_MIN));
            llvm::Value* is_neg1_pre = ctx_.builder().CreateICmpEQ(right_int,
                llvm::ConstantInt::get(ctx_.int64Type(), -1));
            llvm::Value* is_overflow_pre = ctx_.builder().CreateAnd(is_min_pre, is_neg1_pre);
            llvm::BasicBlock* pre_ok_bb = llvm::BasicBlock::Create(
                ctx_.context(), "div_overflow_ok", func);
            ctx_.builder().CreateCondBr(is_overflow_pre, bignum_path, pre_ok_bb);
            ctx_.builder().SetInsertPoint(pre_ok_bb);
        }
        // Check if division is exact
        llvm::Value* remainder = ctx_.builder().CreateSRem(left_int, right_int);
        llvm::Value* is_exact = ctx_.builder().CreateICmpEQ(remainder,
            llvm::ConstantInt::get(ctx_.int64Type(), 0));

        llvm::BasicBlock* div_exact_bb = llvm::BasicBlock::Create(ctx_.context(), "div_int_exact", func);
        llvm::BasicBlock* div_inexact_bb = llvm::BasicBlock::Create(ctx_.context(), "div_int_inexact", func);
        ctx_.builder().CreateCondBr(is_exact, div_exact_bb, div_inexact_bb);

        // Exact: return integer result. Overflow case
        // (INT64_MIN / -1) was caught upstream before the SRem that
        // feeds is_exact.
        ctx_.builder().SetInsertPoint(div_exact_bb);
        llvm::Value* exact_div = ctx_.builder().CreateSDiv(left_int, right_int);
        llvm::Value* exact_tagged = tagged_.packInt64(exact_div, true);
        ctx_.builder().CreateBr(merge);

        // Inexact: produce exact rational num/denom (R7RS: exact division stays exact)
        ctx_.builder().SetInsertPoint(div_inexact_bb);
        llvm::Value* arena_ptr_rat = getArenaPtr(ctx_);
        llvm::Value* rat_ptr = ctx_.builder().CreateCall(
            getRationalCreateFunc(ctx_), {arena_ptr_rat, left_int, right_int}, "rat_div_ptr");
        llvm::Value* inexact_tagged = tagged_.packHeapPtr(rat_ptr);
        ctx_.builder().CreateBr(merge);

        // Merge all non-AD paths
        ctx_.builder().SetInsertPoint(merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 10, "div_result");
        phi->addIncoming(i128_div_tagged, i128_exit);
        phi->addIncoming(div_twr, div_twr_exit);
        phi->addIncoming(bn_div_tagged, bignum_exit);
        phi->addIncoming(rat_div_tagged, rational_exit);
        phi->addIncoming(vec_result, vector_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(complex_tagged, complex_exit);
        phi->addIncoming(dbl_tagged, dbl_exit_bb);
        phi->addIncoming(exact_tagged, div_exact_bb);
        phi->addIncoming(inexact_tagged, div_inexact_bb);

        return phi;
    }, "div");
    });
        });
    std::array<llvm::Value*, 3> src_loc = currentSourceLocationArgs();
    return ctx_.builder().CreateCall(outline,
        {left, right, src_loc[0], src_loc[1], src_loc[2]});
}

// === Other Operations (mod, neg, abs, type coercion) ===

/**
 * @brief Polymorphic Scheme `modulo` operation.
 *
 * Dispatches to the bignum runtime (op code 4) when either operand is a
 * bignum; then, when either operand is inexact, computes the FLOORED
 * remainder in double precision (`frem` == C `fmod`, plus the same sign
 * correction) so exactness contagion holds; otherwise unpacks int64 operands,
 * raises a divide-by-zero exception on a zero divisor, and computes the result
 * via LLVM's `srem` followed by a floor-mod sign correction (R7RS `modulo`:
 * the result has the same sign as the divisor, unlike C's truncating `srem`).
 *
 * NOTE: the live `modulo` builtin is lowered by codegenModulo() in
 * llvm_codegen.cpp; this method mirrors that semantics for any future caller.
 *
 * @param left Tagged dividend.
 * @param right Tagged divisor.
 * @return Tagged int64 (or bignum) result.
 */
llvm::Value* ArithmeticCodegen::mod(llvm::Value* left, llvm::Value* right) {
    // R7RS modulo: result has same sign as divisor
    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* bn_path = llvm::BasicBlock::Create(ctx_.context(), "mod_bn", func);
    llvm::BasicBlock* chk_dbl = llvm::BasicBlock::Create(ctx_.context(), "mod_check_dbl", func);
    llvm::BasicBlock* dbl_path = llvm::BasicBlock::Create(ctx_.context(), "mod_double", func);
    llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "mod_int", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "mod_merge", func);
    llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "mod_i128", func);
    llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "mod_check_bignum", func);

    ctx_.builder().CreateCondBr(emitIsI128Check(left, right), i128_path, check_bignum);
    ctx_.builder().SetInsertPoint(i128_path);
    // Generic modulo is R7RS floor-remainder, not the fixed-width
    // i128-remainder operation. Keep this helper aligned with codegenModulo()
    // and with the VM's modulo/floor-remainder dispatch.
    llvm::Value* i128_mod_tagged = emitI128BinaryCall(left, right, 6);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(check_bignum);
    llvm::Value* any_bignum = emitIsBignumCheck(left, right);
    ctx_.builder().CreateCondBr(any_bignum, bn_path, chk_dbl);

    ctx_.builder().SetInsertPoint(bn_path);
    llvm::Value* bn_mod_tagged = emitBignumBinaryCall(left, right, 4);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* bn_exit = ctx_.builder().GetInsertBlock();

    // Flonum dispatch — an inexact operand makes the result inexact (R7RS
    // exactness contagion), so `modulo` must be the FLOORED remainder computed
    // in double precision. Without this branch a DOUBLE operand fell into the
    // int64 path below, whose unpackInt64 reads the IEEE-754 bit pattern
    // rather than the numeric value. Mirrors codegenModulo().
    ctx_.builder().SetInsertPoint(chk_dbl);
    llvm::Value* mod_l_dbl = ctx_.builder().CreateICmpEQ(
        tagged_.getBaseType(tagged_.getType(left)),
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* mod_r_dbl = ctx_.builder().CreateICmpEQ(
        tagged_.getBaseType(tagged_.getType(right)),
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateOr(mod_l_dbl, mod_r_dbl, "mod_any_double"),
        dbl_path, int_path);

    ctx_.builder().SetInsertPoint(dbl_path);
    llvm::Value* mod_a_dbl = extractAsDouble(left);
    llvm::Value* mod_b_dbl = extractAsDouble(right);
    llvm::Value* mod_dzero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    // R7RS 6.2.6: it is an error if the divisor is zero — raise, matching the
    // int64 path rather than quietly answering +nan.0.
    llvm::BasicBlock* dbl_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "mod_dbl_zero", func);
    llvm::BasicBlock* dbl_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "mod_dbl_safe", func);
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateFCmpOEQ(mod_b_dbl, mod_dzero, "mod_dbl_zero_check"),
        dbl_zero_bb, dbl_safe_bb);
    ctx_.builder().SetInsertPoint(dbl_zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();
    ctx_.builder().SetInsertPoint(dbl_safe_bb);
    // frem is C's fmod (TRUNCATED, sign of the dividend); fold into the
    // divisor's sign for R7RS `modulo` / `floor-remainder`.
    llvm::Value* dbl_rem = ctx_.builder().CreateFRem(mod_a_dbl, mod_b_dbl, "mod_fmod");
    llvm::Value* dbl_signs_differ = ctx_.builder().CreateXor(
        ctx_.builder().CreateFCmpOLT(dbl_rem, mod_dzero, "mod_dbl_rem_neg"),
        ctx_.builder().CreateFCmpOLT(mod_b_dbl, mod_dzero, "mod_dbl_div_neg"),
        "mod_dbl_signs_differ");
    llvm::Value* dbl_need_adjust = ctx_.builder().CreateAnd(dbl_signs_differ,
        ctx_.builder().CreateFCmpONE(dbl_rem, mod_dzero, "mod_dbl_rem_nonzero"),
        "mod_dbl_need_adjust");
    llvm::Value* dbl_mod = ctx_.builder().CreateSelect(dbl_need_adjust,
        ctx_.builder().CreateFAdd(dbl_rem, mod_b_dbl, "mod_dbl_adjusted"),
        dbl_rem, "mod_dbl_result");
    llvm::Value* dbl_mod_tagged = tagged_.packDouble(dbl_mod);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* dbl_exit = ctx_.builder().GetInsertBlock();

    // Integer path
    ctx_.builder().SetInsertPoint(int_path);
    llvm::Value* left_int = tagged_.unpackInt64(left);
    llvm::Value* right_int = tagged_.unpackInt64(right);

    // Check for division by zero
    llvm::Value* is_zero = ctx_.builder().CreateICmpEQ(right_int,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), "mod_zero_check");

    llvm::BasicBlock* zero_bb = llvm::BasicBlock::Create(ctx_.context(), "mod_zero", func);
    llvm::BasicBlock* safe_bb = llvm::BasicBlock::Create(ctx_.context(), "mod_safe", func);

    ctx_.builder().CreateCondBr(is_zero, zero_bb, safe_bb);

    // Division by zero path - raise exception
    ctx_.builder().SetInsertPoint(zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();

    // Safe path - perform modulo (floor semantics: sign of divisor).
    ctx_.builder().SetInsertPoint(safe_bb);
    // MIN/-1 has remainder zero, but LLVM srem on those operands is poison.
    // Select a safe divisor BEFORE srem so no overflowing division is emitted.
    llvm::Value* mod_overflow = ctx_.builder().CreateAnd(
        ctx_.builder().CreateICmpEQ(left_int,
            llvm::ConstantInt::getSigned(ctx_.int64Type(), INT64_MIN)),
        ctx_.builder().CreateICmpEQ(right_int,
            llvm::ConstantInt::getSigned(ctx_.int64Type(), -1)), "mod_int_overflow");
    llvm::Value* mod_divisor = ctx_.builder().CreateSelect(mod_overflow,
        llvm::ConstantInt::get(ctx_.int64Type(), 1), right_int, "mod_safe_divisor");
    llvm::Value* srem = ctx_.builder().CreateSRem(left_int, mod_divisor, "mod_srem");
    llvm::Value* zero_v = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    llvm::Value* rem_neg = ctx_.builder().CreateICmpSLT(srem, zero_v, "mod_rem_neg");
    llvm::Value* div_neg = ctx_.builder().CreateICmpSLT(right_int, zero_v, "mod_div_neg");
    llvm::Value* signs_differ = ctx_.builder().CreateXor(rem_neg, div_neg, "mod_signs_differ");
    llvm::Value* rem_nonzero = ctx_.builder().CreateICmpNE(srem, zero_v, "mod_rem_nonzero");
    llvm::Value* need_adjust = ctx_.builder().CreateAnd(signs_differ, rem_nonzero, "mod_need_adjust");
    llvm::Value* adjusted = ctx_.builder().CreateAdd(srem, right_int, "mod_adjusted");
    llvm::Value* int_result = ctx_.builder().CreateSelect(need_adjust, adjusted, srem, "mod_result");
    llvm::Value* int_tagged = tagged_.packInt64(int_result, true);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "mod_result_phi");
    phi->addIncoming(i128_mod_tagged, i128_exit);
    phi->addIncoming(bn_mod_tagged, bn_exit);
    phi->addIncoming(dbl_mod_tagged, dbl_exit);
    phi->addIncoming(int_tagged, int_exit);

    return phi;
}

/**
 * @brief Polymorphic Scheme unary negation.
 *
 * Dispatches through withADUnaryDispatch for reverse-mode AD nodes, then
 * (freezing reverse-tape operands to jets per ESH-0093) handles bignum
 * negation via the runtime dispatcher (op 7), complex negation, double
 * negation (`fneg`), and int64 negation.
 *
 * @param operand Tagged operand to negate.
 * @return Tagged value holding the negation.
 */
llvm::Value* ArithmeticCodegen::neg(llvm::Value* operand) {
    // ESH-0093: see add() — freeze reverse-tape operands to jets inside
    // forward-mode AD.
    operand = autodiff_.maybeJetLiftTapeOperand(operand);
    return withADUnaryDispatch(operand, 11 /*AD_NODE_NEG*/, [&]() -> llvm::Value* {
        llvm::Value* type_tag = tagged_.getType(operand);
        llvm::Value* base_type = tagged_.getBaseType(type_tag);

        llvm::Value* is_heap = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* is_complex = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* bignum_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_bignum", func);
        llvm::BasicBlock* i128_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_i128", func);
        llvm::BasicBlock* check_heap_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_check_heap", func);
        llvm::BasicBlock* check_complex = llvm::BasicBlock::Create(ctx_.context(), "neg_check_complex", func);
        llvm::BasicBlock* complex_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_complex", func);
        llvm::BasicBlock* check_double_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_check_double", func);
        llvm::BasicBlock* double_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_double", func);
        llvm::BasicBlock* int_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_int", func);
        llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "neg_merge", func);

        llvm::Value* is_i128 = emitIsI128Check(operand, operand);
        ctx_.builder().CreateCondBr(is_i128, i128_bb, check_heap_bb);

        ctx_.builder().SetInsertPoint(i128_bb);
        llvm::Value* i128_result = emitI128NegCall(operand);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(check_heap_bb);
        ctx_.builder().CreateCondBr(is_heap, bignum_bb, check_complex);

        // Bignum negation via runtime dispatch (op 7 = neg)
        ctx_.builder().SetInsertPoint(bignum_bb);
        llvm::Value* bn_neg_result = emitBignumBinaryCall(operand, operand, 7);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* bignum_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(check_complex);
        ctx_.builder().CreateCondBr(is_complex, complex_bb, check_double_bb);

        // Complex negation
        ctx_.builder().SetInsertPoint(complex_bb);
        llvm::Value* z = complex_.unpackComplexFromTagged(operand);
        llvm::Value* neg_z = complex_.complexNeg(z);
        llvm::Value* complex_result = complex_.packComplexToTagged(neg_z);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* complex_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(check_double_bb);
        ctx_.builder().CreateCondBr(is_double, double_bb, int_bb);

        // Double negation
        ctx_.builder().SetInsertPoint(double_bb);
        llvm::Value* dbl_val = tagged_.unpackDouble(operand);
        llvm::Value* neg_dbl = ctx_.builder().CreateFNeg(dbl_val, "neg_double");
        llvm::Value* dbl_result = tagged_.packDouble(neg_dbl);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* double_exit = ctx_.builder().GetInsertBlock();

        // Integer negation
        ctx_.builder().SetInsertPoint(int_bb);
        llvm::Value* int_val = tagged_.unpackInt64(operand);
        llvm::Value* neg_int = ctx_.builder().CreateNeg(int_val, "neg_int");
        llvm::Value* int_result = tagged_.packInt64(neg_int, true);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

        // Merge
        ctx_.builder().SetInsertPoint(merge_bb);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 5, "neg_result");
        phi->addIncoming(i128_result, i128_exit);
        phi->addIncoming(bn_neg_result, bignum_exit);
        phi->addIncoming(complex_result, complex_exit);
        phi->addIncoming(dbl_result, double_exit);
        phi->addIncoming(int_result, int_exit);

        return phi;
    });
}

/**
 * @brief Polymorphic Scheme `abs`.
 *
 * Dispatches through withADUnaryDispatch for AD nodes. For bignum operands,
 * compares against zero via the runtime and negates if negative. For
 * doubles, selects between the value and its negation based on sign. For
 * int64 operands, handles the INT64_MIN edge case (whose negation overflows
 * int64) by promoting to bignum and negating via `eshkol_bignum_from_int64`
 * / `eshkol_bignum_neg`; all other int64 values are negated in place when
 * negative.
 *
 * @param operand Tagged operand.
 * @return Tagged value holding the absolute value.
 */
llvm::Value* ArithmeticCodegen::abs(llvm::Value* operand) {
    // ESH-0093: see add() — freeze reverse-tape operands to jets inside
    // forward-mode AD.
    operand = autodiff_.maybeJetLiftTapeOperand(operand);
    return withADUnaryDispatch(operand, 42 /*AD_NODE_ABS*/, [&]() -> llvm::Value* {
      // SW-212: a forward jet or a Taylor carrier takes the kernel's abs rule
      // (|x| with sign(x) on every higher coefficient). The arms below read a
      // number's payload: a jet fell to the int64 arm and a tower to the
      // bignum arm, so `magnitude` of a real carrier answered 0.
      llvm::Function* abs_fn = ctx_.builder().GetInsertBlock()->getParent();
      llvm::BasicBlock* abs_carrier = llvm::BasicBlock::Create(ctx_.context(), "abs_carrier", abs_fn);
      llvm::BasicBlock* abs_number = llvm::BasicBlock::Create(ctx_.context(), "abs_number", abs_fn);
      llvm::BasicBlock* abs_join = llvm::BasicBlock::Create(ctx_.context(), "abs_join", abs_fn);
      llvm::Value* abs_is_jet = ctx_.builder().CreateICmpEQ(tagged_.getBaseType(tagged_.getType(operand)),
          llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
      ctx_.builder().CreateCondBr(ctx_.builder().CreateOr(abs_is_jet, emitIsTaylorSingle(operand)),
                                  abs_carrier, abs_number);
      ctx_.builder().SetInsertPoint(abs_carrier);
      llvm::Value* abs_carrier_result = emitTaylorUnaryCall(operand, eshkol_taylor_unary_opcode("abs"));
      llvm::BasicBlock* abs_carrier_exit = ctx_.builder().GetInsertBlock();
      ctx_.builder().CreateBr(abs_join);
      ctx_.builder().SetInsertPoint(abs_number);
      llvm::Value* abs_number_result = [&]() -> llvm::Value* {
        llvm::Value* type_tag = tagged_.getType(operand);
        llvm::Value* base_type = tagged_.getBaseType(type_tag);

        llvm::Value* is_heap = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_type,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();

        // Task #113: R7RS defines `abs` on the reals; the complex counterpart
        // is `magnitude`. Without this guard a complex operand fell through to
        // the int64 arm below and printed its heap address
        // (`(abs (make-rectangular 3.0 4.0))` => 4698660432). Raise instead —
        // emitRaise closes the block with `unreachable`, so the arms below
        // keep their existing PHI structure untouched.
        {
            llvm::BasicBlock* abs_cpx_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_complex", func);
            llvm::BasicBlock* abs_real_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_real", func);
            llvm::Value* is_complex = ctx_.builder().CreateICmpEQ(base_type,
                llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
            ctx_.builder().CreateCondBr(is_complex, abs_cpx_bb, abs_real_bb);
            ctx_.builder().SetInsertPoint(abs_cpx_bb);
            ctx_.emitRaise("abs: argument is a complex number and abs is defined "
                           "on the reals only (use magnitude for |z|)");
            ctx_.builder().SetInsertPoint(abs_real_bb);
        }
        llvm::BasicBlock* heap_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_heap", func);
        llvm::BasicBlock* i128_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_i128", func);
        llvm::BasicBlock* check_heap = llvm::BasicBlock::Create(ctx_.context(), "abs_check_heap", func);
        llvm::BasicBlock* check_dbl = llvm::BasicBlock::Create(ctx_.context(), "abs_check_dbl", func);
        llvm::BasicBlock* double_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_double", func);
        llvm::BasicBlock* int_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_int", func);
        llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_merge", func);

        ctx_.builder().CreateCondBr(emitIsI128Check(operand, operand), i128_bb, check_heap);

        ctx_.builder().SetInsertPoint(i128_bb);
        llvm::Value* i128_zero = tagged_.packInt64(
            llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
        llvm::Value* i128_negative = emitI128CompareI1(operand, i128_zero, 1);
        llvm::Value* i128_negated = emitI128NegCall(operand);
        llvm::Value* i128_abs_result = ctx_.builder().CreateSelect(
            i128_negative, i128_negated, operand, "abs_i128_result");
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(check_heap);
        ctx_.builder().CreateCondBr(is_heap, heap_bb, check_dbl);

        // Bignum abs via runtime: compare to 0, negate if negative
        ctx_.builder().SetInsertPoint(heap_bb);
        llvm::Value* zero_tagged = tagged_.packInt64(
            llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
        llvm::Value* cmp_result = emitBignumCompareCall(operand, zero_tagged, 0); // lt
        llvm::Value* is_negative = tagged_.unpackBool(cmp_result);

        llvm::BasicBlock* neg_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_bn_neg", func);
        llvm::BasicBlock* pos_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_bn_pos", func);
        llvm::BasicBlock* bn_merge = llvm::BasicBlock::Create(ctx_.context(), "abs_bn_merge", func);
        ctx_.builder().CreateCondBr(is_negative, neg_bb, pos_bb);

        ctx_.builder().SetInsertPoint(neg_bb);
        llvm::Value* negated = emitBignumBinaryCall(operand, operand, 7); // neg
        ctx_.builder().CreateBr(bn_merge);
        llvm::BasicBlock* neg_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(pos_bb);
        ctx_.builder().CreateBr(bn_merge);
        llvm::BasicBlock* pos_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(bn_merge);
        llvm::PHINode* heap_result = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "abs_bn");
        heap_result->addIncoming(negated, neg_exit);
        heap_result->addIncoming(operand, pos_exit);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* heap_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(check_dbl);
        ctx_.builder().CreateCondBr(is_double, double_bb, int_bb);

        // Double abs
        ctx_.builder().SetInsertPoint(double_bb);
        llvm::Value* dbl_val = tagged_.unpackDouble(operand);
        llvm::Value* neg_dbl = ctx_.builder().CreateFNeg(dbl_val);
        llvm::Value* is_neg_dbl = ctx_.builder().CreateFCmpOLT(dbl_val,
            llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
        llvm::Value* abs_dbl = ctx_.builder().CreateSelect(is_neg_dbl, neg_dbl, dbl_val, "abs_double");
        llvm::Value* dbl_result = tagged_.packDouble(abs_dbl);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* double_exit = ctx_.builder().GetInsertBlock();

        // Integer abs — handle INT64_MIN overflow by promoting to bignum
        ctx_.builder().SetInsertPoint(int_bb);
        llvm::Value* int_val = tagged_.unpackInt64(operand);
        llvm::Value* is_neg_int = ctx_.builder().CreateICmpSLT(int_val,
            llvm::ConstantInt::get(ctx_.int64Type(), 0));
        llvm::Value* is_int64_min = ctx_.builder().CreateICmpEQ(int_val,
            llvm::ConstantInt::get(ctx_.int64Type(), INT64_MIN));

        llvm::BasicBlock* int_bignum_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_int_bignum", func);
        llvm::BasicBlock* int_normal_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_int_normal", func);
        llvm::BasicBlock* int_merge_bb = llvm::BasicBlock::Create(ctx_.context(), "abs_int_merge", func);
        ctx_.builder().CreateCondBr(is_int64_min, int_bignum_bb, int_normal_bb);

        // INT64_MIN path: promote to bignum then negate
        ctx_.builder().SetInsertPoint(int_bignum_bb);
        llvm::Value* arena = getArenaPtr(ctx_);
        llvm::FunctionType* from_i64_type = llvm::FunctionType::get(
            ctx_.ptrType(), {ctx_.ptrType(), ctx_.int64Type()}, false);
        llvm::FunctionCallee from_i64_fn = ctx_.module().getOrInsertFunction(
            "eshkol_bignum_from_int64", from_i64_type);
        llvm::Value* as_bn = ctx_.builder().CreateCall(from_i64_fn, {arena, int_val}, "abs_as_bn");
        llvm::FunctionType* bn_neg_type = llvm::FunctionType::get(
            ctx_.ptrType(), {ctx_.ptrType(), ctx_.ptrType()}, false);
        llvm::FunctionCallee bn_neg_fn = ctx_.module().getOrInsertFunction(
            "eshkol_bignum_neg", bn_neg_type);
        llvm::Value* abs_bn = ctx_.builder().CreateCall(bn_neg_fn, {arena, as_bn}, "abs_int_bn");
        llvm::Value* bn_tagged = tagged_.packPtr(abs_bn, ESHKOL_VALUE_HEAP_PTR);
        ctx_.builder().CreateBr(int_merge_bb);
        llvm::BasicBlock* int_bn_exit = ctx_.builder().GetInsertBlock();

        // Normal int path
        ctx_.builder().SetInsertPoint(int_normal_bb);
        llvm::Value* neg_int = ctx_.builder().CreateNeg(int_val);
        llvm::Value* abs_int = ctx_.builder().CreateSelect(is_neg_int, neg_int, int_val, "abs_int");
        llvm::Value* int_normal_result = tagged_.packInt64(abs_int, true);
        ctx_.builder().CreateBr(int_merge_bb);
        llvm::BasicBlock* int_normal_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(int_merge_bb);
        llvm::PHINode* int_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "abs_int_merged");
        int_phi->addIncoming(bn_tagged, int_bn_exit);
        int_phi->addIncoming(int_normal_result, int_normal_exit);
        ctx_.builder().CreateBr(merge_bb);
        llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

        // Merge
        ctx_.builder().SetInsertPoint(merge_bb);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "abs_result");
        phi->addIncoming(i128_abs_result, i128_exit);
        phi->addIncoming(heap_result, heap_exit);
        phi->addIncoming(dbl_result, double_exit);
        phi->addIncoming(int_phi, int_exit);

        return phi;
      }();
      llvm::BasicBlock* abs_number_exit = ctx_.builder().GetInsertBlock();
      ctx_.builder().CreateBr(abs_join);
      ctx_.builder().SetInsertPoint(abs_join);
      llvm::PHINode* abs_out = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "abs_value");
      abs_out->addIncoming(abs_carrier_result, abs_carrier_exit);
      abs_out->addIncoming(abs_number_result, abs_number_exit);
      return abs_out;
    });
}

/**
 * @brief Converts a tagged int64 value to a tagged double via `sitofp`.
 *
 * @param int_tagged Tagged value known to hold an int64.
 * @return Tagged double value.
 */
llvm::Value* ArithmeticCodegen::intToDouble(llvm::Value* int_tagged) {
    llvm::Value* int_val = tagged_.unpackInt64(int_tagged);
    llvm::Value* dbl_val = ctx_.builder().CreateSIToFP(int_val, ctx_.doubleType(), "int_to_double");
    return tagged_.packDouble(dbl_val);
}

/**
 * @brief Converts a tagged double value to a tagged int64 via `fptosi`.
 *
 * @param double_tagged Tagged value known to hold a double.
 * @return Tagged int64 value.
 */
llvm::Value* ArithmeticCodegen::doubleToInt(llvm::Value* double_tagged) {
    llvm::Value* dbl_val = tagged_.unpackDouble(double_tagged);
    llvm::Value* int_val = ctx_.builder().CreateFPToSI(dbl_val, ctx_.int64Type(), "double_to_int");
    return tagged_.packInt64(int_val, true);
}

/**
 * @brief Extracts the numeric value of any tagged operand as a raw LLVM double.
 *
 * Handles (in dispatch order): raw (untagged) double/int64 LLVM values passed
 * through unchanged/converted; then, for tagged values, a multi-way dispatch
 * on base type: CALLABLE AD nodes (loads the primal from field 1 of the AD
 * node struct), DUAL_NUMBER (loads the primal from field 0, dropping the
 * derivative), DOUBLE (direct unpack), HEAP_PTR (dispatches further on the
 * heap subtype header: rational via `eshkol_rational_to_double`, Taylor
 * tower via `eshkol_taylor_c0` (its primal coefficient), bignum via
 * `eshkol_bignum_to_double`, or 0.0 for any other non-numeric heap object to
 * avoid a crash), and INT64 (`sitofp`).
 *
 * @param tagged_val Tagged Scheme value (or raw double/int64 LLVM value).
 * @return Raw double LLVM value representing the operand's numeric value, or
 *         nullptr if `tagged_val` is null.
 */
llvm::Value* ArithmeticCodegen::extractAsDouble(llvm::Value* tagged_val) {
    if (!tagged_val) {
        eshkol_error("arithmetic: null operand in extractAsDouble");
        return nullptr;
    }

    // Handle raw double - return as-is
    if (tagged_val->getType()->isDoubleTy()) return tagged_val;

    // Handle raw int64 - convert to double
    if (tagged_val->getType()->isIntegerTy(64)) {
        return ctx_.builder().CreateSIToFP(tagged_val, ctx_.doubleType());
    }

    // Handle tagged value with 5-way dispatch: CALLABLE(AD node), DUAL_NUMBER, DOUBLE, HEAP_PTR(bignum/rational), INT64
    llvm::Value* type_tag = tagged_.getType(tagged_val);
    llvm::Value* base_type = tagged_.getBaseType(type_tag);

    llvm::Value* is_callable = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* is_dual = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* is_double = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* is_heap_ptr = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* ad_check_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_ad_check", func);
    llvm::BasicBlock* ad_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_ad", func);
    llvm::BasicBlock* dual_check_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_dual_check", func);
    llvm::BasicBlock* dual_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_dual", func);
    llvm::BasicBlock* dbl_check_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_dbl_check", func);
    llvm::BasicBlock* dbl_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_dbl", func);
    llvm::BasicBlock* heap_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_heap", func);
    llvm::BasicBlock* int_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_int", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_merge", func);

    // First check: CALLABLE → potential AD node (must extract primal value)
    ctx_.builder().CreateCondBr(is_callable, ad_check_bb, dual_check_bb);

    // AD CHECK: Verify subtype is AD_NODE, extract primal double from field 1
    ctx_.builder().SetInsertPoint(ad_check_bb);
    llvm::Value* is_ad = tagged_.checkCallableSubtype(tagged_val, CALLABLE_SUBTYPE_AD_NODE);
    ctx_.builder().CreateCondBr(is_ad, ad_bb, dual_check_bb);

    // AD NODE PATH: Load primal value (field 1 = double value)
    ctx_.builder().SetInsertPoint(ad_bb);
    llvm::Value* ad_ptr = tagged_.unpackPtr(tagged_val);
    llvm::Value* ad_val_ptr = ctx_.builder().CreateStructGEP(
        ctx_.adNodeType(), ad_ptr, 1);
    llvm::Value* ad_val = ctx_.builder().CreateLoad(ctx_.doubleType(), ad_val_ptr, "ad_primal");
    ctx_.builder().CreateBr(merge_bb);
    ad_bb = ctx_.builder().GetInsertBlock();

    // DUAL NUMBER CHECK: forward-mode dual carries primal in field 0.
    // Extracting as double drops the derivative — comparisons, prints,
    // and any code that asks "what scalar does this dual represent?"
    // all want the primal.
    ctx_.builder().SetInsertPoint(dual_check_bb);
    ctx_.builder().CreateCondBr(is_dual, dual_bb, dbl_check_bb);

    // DUAL PATH: load the eshkol_dual_number_t pointed to by the
    // tagged value's data field, then read field 0 (value).
    ctx_.builder().SetInsertPoint(dual_bb);
    llvm::Value* dual_ptr = tagged_.unpackPtr(tagged_val);
    llvm::Value* dual_val_ptr = ctx_.builder().CreateStructGEP(
        ctx_.dualNumberType(), dual_ptr, 0);
    llvm::Value* dual_val = ctx_.builder().CreateLoad(ctx_.doubleType(), dual_val_ptr, "dual_primal");
    ctx_.builder().CreateBr(merge_bb);
    dual_bb = ctx_.builder().GetInsertBlock();

    // Double check
    ctx_.builder().SetInsertPoint(dbl_check_bb);
    ctx_.builder().CreateCondBr(is_double, dbl_bb, heap_bb);

    // Double path: unpack directly
    ctx_.builder().SetInsertPoint(dbl_bb);
    llvm::Value* dbl_val = tagged_.unpackDouble(tagged_val);
    ctx_.builder().CreateBr(merge_bb);
    dbl_bb = ctx_.builder().GetInsertBlock();

    // Heap pointer path: check subtype for rational or bignum, convert to double
    ctx_.builder().SetInsertPoint(heap_bb);
    llvm::BasicBlock* heap_dispatch_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_heap_dispatch", func);
    ctx_.builder().CreateCondBr(is_heap_ptr, heap_dispatch_bb, int_bb);

    // Read heap subtype header at ptr-8
    ctx_.builder().SetInsertPoint(heap_dispatch_bb);
    llvm::Value* heap_ptr = tagged_.unpackPtr(tagged_val);
    llvm::Value* header_ptr = ctx_.builder().CreateGEP(
        ctx_.int8Type(), heap_ptr, llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    llvm::Value* subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), header_ptr, "heap_subtype");
    llvm::Value* is_rational = ctx_.builder().CreateICmpEQ(subtype,
        llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_RATIONAL));
    llvm::BasicBlock* rational_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_rational", func);
    llvm::BasicBlock* bignum_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_bignum", func);
    ctx_.builder().CreateCondBr(is_rational, rational_bb, bignum_bb);

    // Rational path: call eshkol_rational_to_double(ptr)
    ctx_.builder().SetInsertPoint(rational_bb);
    llvm::FunctionType* rat_to_dbl_type = llvm::FunctionType::get(
        ctx_.doubleType(), {ctx_.ptrType()}, false);
    llvm::FunctionCallee rat_to_dbl = ctx_.module().getOrInsertFunction(
        "eshkol_rational_to_double", rat_to_dbl_type);
    llvm::Value* rat_dbl = ctx_.builder().CreateCall(rat_to_dbl, {heap_ptr}, "rat_to_dbl");
    ctx_.builder().CreateBr(merge_bb);
    rational_bb = ctx_.builder().GetInsertBlock();

    // ESH-0186: a Taylor tower coerces to its primal coefficient c[0].
    ctx_.builder().SetInsertPoint(bignum_bb);
    llvm::Value* ead_is_taylor = ctx_.builder().CreateICmpEQ(subtype,
        llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TAYLOR));
    llvm::BasicBlock* ead_taylor_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_taylor", func);
    llvm::BasicBlock* ead_bignum2_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_bignum2", func);
    ctx_.builder().CreateCondBr(ead_is_taylor, ead_taylor_bb, ead_bignum2_bb);

    ctx_.builder().SetInsertPoint(ead_taylor_bb);
    llvm::Value* ead_twr_slot = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "ead_twr");
    ctx_.builder().CreateStore(tagged_val, ead_twr_slot);
    llvm::FunctionType* twr_c0_type = llvm::FunctionType::get(
        ctx_.doubleType(), {ctx_.ptrType()}, false);
    llvm::FunctionCallee twr_c0 = ctx_.module().getOrInsertFunction("eshkol_taylor_c0", twr_c0_type);
    llvm::Value* twr_c0_val = ctx_.builder().CreateCall(twr_c0, {ead_twr_slot}, "ead_twr_c0");
    ctx_.builder().CreateBr(merge_bb);
    ead_taylor_bb = ctx_.builder().GetInsertBlock();

    // Bignum/other heap path: verify subtype is bignum before calling eshkol_bignum_to_double.
    // Non-numeric heap types (strings, vectors, etc.) return 0.0 instead of crashing.
    ctx_.builder().SetInsertPoint(ead_bignum2_bb);
    llvm::Value* is_bignum = ctx_.builder().CreateICmpEQ(subtype,
        llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_BIGNUM));
    llvm::BasicBlock* actual_bignum_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_actual_bn", func);
    llvm::BasicBlock* non_numeric_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_non_numeric", func);
    ctx_.builder().CreateCondBr(is_bignum, actual_bignum_bb, non_numeric_bb);

    ctx_.builder().SetInsertPoint(actual_bignum_bb);
    llvm::FunctionType* bn_to_dbl_type = llvm::FunctionType::get(
        ctx_.doubleType(), {ctx_.ptrType()}, false);
    llvm::FunctionCallee bn_to_dbl = ctx_.module().getOrInsertFunction(
        "eshkol_bignum_to_double", bn_to_dbl_type);
    llvm::Value* bn_dbl = ctx_.builder().CreateCall(bn_to_dbl, {heap_ptr}, "bn_to_dbl");
    ctx_.builder().CreateBr(merge_bb);
    actual_bignum_bb = ctx_.builder().GetInsertBlock();

    // Non-numeric heap type (string, vector, etc.) — return 0.0 to avoid crash
    ctx_.builder().SetInsertPoint(non_numeric_bb);
    llvm::Value* zero_fallback = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    ctx_.builder().CreateBr(merge_bb);
    non_numeric_bb = ctx_.builder().GetInsertBlock();

    // Int path: SIToFP.
    //
    // Task #113 — this is the last arm of the dispatch, so before the guard
    // below it was reached by EVERY tag the arms above did not claim, not just
    // ESHKOL_VALUE_INT64. A complex (tag 7), a port, a bool — all had their
    // 64-bit payload sign-converted to a double, which for the pointer-carrying
    // tags means an address is read as a number and leaked to the program
    // (`(abs (make-rectangular 3.0 4.0))` returned 4698660432). Only a genuine
    // INT64 is converted now; anything else falls to the same 0.0 the
    // non-numeric heap arm already yields, so no payload is ever reinterpreted.
    ctx_.builder().SetInsertPoint(int_bb);
    llvm::Value* is_int64 = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::BasicBlock* real_int_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_real_int", func);
    llvm::BasicBlock* non_numeric_tag_bb = llvm::BasicBlock::Create(ctx_.context(), "ead_non_numeric_tag", func);
    ctx_.builder().CreateCondBr(is_int64, real_int_bb, non_numeric_tag_bb);

    ctx_.builder().SetInsertPoint(real_int_bb);
    llvm::Value* int_val = tagged_.unpackInt64(tagged_val);
    llvm::Value* int_as_dbl = ctx_.builder().CreateSIToFP(int_val, ctx_.doubleType());
    ctx_.builder().CreateBr(merge_bb);
    real_int_bb = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(non_numeric_tag_bb);
    llvm::Value* tag_zero_fallback = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    ctx_.builder().CreateBr(merge_bb);
    non_numeric_tag_bb = ctx_.builder().GetInsertBlock();

    // Merge
    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.doubleType(), 9, "as_double");
    phi->addIncoming(ad_val, ad_bb);
    phi->addIncoming(dual_val, dual_bb);
    phi->addIncoming(dbl_val, dbl_bb);
    phi->addIncoming(rat_dbl, rational_bb);
    phi->addIncoming(bn_dbl, actual_bignum_bb);
    phi->addIncoming(twr_c0_val, ead_taylor_bb);
    phi->addIncoming(zero_fallback, non_numeric_bb);
    phi->addIncoming(int_as_dbl, real_int_bb);
    phi->addIncoming(tag_zero_fallback, non_numeric_tag_bb);
    return phi;
}

// === Polymorphic Comparison ===
// R7RS: Numeric comparison operators (= < > <= >=) only work on numbers.
// Non-numeric operands should signal an error.

/**
 * @brief Polymorphic Scheme numeric comparison (`=`, `<`, `>`, `<=`, `>=`).
 *
 * Both operands must be numbers (ints, doubles, bignums, rationals, Taylor
 * towers, dual numbers, AD-node CALLABLEs) or characters (accepted by
 * codepoint for stdlib compatibility); otherwise raises a type error via
 * emitOperandTypeError naming the offending non-numeric operand. Numeric
 * operands are dispatched in priority order: bignum runtime comparison,
 * rational runtime comparison (checked before double since rationals are
 * HEAP_PTR), then double comparison (covers double/AD/dual/Taylor operands,
 * all reduced to primal doubles via extractAsDouble) via LLVM `fcmp`, and
 * finally int64 comparison via `icmp`.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @param operation Comparison kind: one of "lt", "gt", "eq", "le", "ge".
 * @return Tagged boolean result of the comparison.
 */
llvm::Value* ArithmeticCodegen::compare(llvm::Value* left, llvm::Value* right,
                                         const std::string& operation) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in compare/%s (left=%p, right=%p)", operation.c_str(), (void*)left, (void*)right);
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // Extract type tags
    // Use getBaseType() to properly handle legacy types (VECTOR_PTR=34, TENSOR_PTR=35, etc.)
    // DO NOT use 0x0F mask - 34 & 0x0F = 2 (DOUBLE) which is WRONG!
    llvm::Value* left_type = tagged_.getType(left);
    llvm::Value* right_type = tagged_.getType(right);

    llvm::Value* left_base = tagged_.getBaseType(left_type);
    llvm::Value* right_base = tagged_.getBaseType(right_type);

    // Check operand types
    llvm::Value* left_is_double = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* right_is_double = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* any_double = ctx_.builder().CreateOr(left_is_double, right_is_double);

    llvm::Value* left_is_int = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* right_is_int = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));

    llvm::Value* left_is_heap = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    llvm::Value* right_is_heap = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    // AD NODE AWARENESS: CALLABLE type may contain AD nodes (primal extracted by extractAsDouble)
    llvm::Value* left_is_callable = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* right_is_callable = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* any_callable = ctx_.builder().CreateOr(left_is_callable, right_is_callable);

    // DUAL NUMBER AWARENESS: forward-mode AD dual numbers carry a primal value
    // in field 0 of the heap-allocated dual struct.  Comparisons against scalars
    // use the primal (dropping the derivative) — the standard semantics in
    // every other AD system (Julia ForwardDiff, JAX, autograd, Stan).  Without
    // this branch, conditionals inside a forward-mode AD-traced function would
    // raise "Type error in <: expected number" the moment the AD harness
    // pushed a dual through them.  See examples/differentiable_physics.esk
    // for the canonical motivating case.
    llvm::Value* left_is_dual = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* right_is_dual = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* any_dual = ctx_.builder().CreateOr(left_is_dual, right_is_dual);

    llvm::Value* left_is_i128 = emitIsI128Check(left, left);
    llvm::Value* right_is_i128 = emitIsI128Check(right, right);

    // CHAR ACCEPTANCE: numeric comparisons accept characters by their codepoint.
    // Stdlib code historically wrote `(= c 32)` to test for a space byte
    // because string-ref returns a CHAR (data field = codepoint as int64).
    // Rejecting the comparison forced every caller to wrap with
    // `char->integer`, which the agent project filed as a bug.  Treat
    // CHAR as INT64 here — the data field already has the right shape,
    // so the int path Just Works without further changes.  Mixed CHAR /
    // DOUBLE goes through extractAsDouble's int fallback (SIToFP on
    // field 4), which is also correct.
    llvm::Value* left_is_char = ctx_.builder().CreateICmpEQ(left_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CHAR));
    llvm::Value* right_is_char = ctx_.builder().CreateICmpEQ(right_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CHAR));

    // R7RS-ish compliance: both operands must be numbers OR characters.
    // (Strict R7RS would reject CHAR; we follow the looser Lisp tradition
    // here because the alternative is a stdlib-wide audit and silent
    // error in real programs.)
    // A heap pointer only counts as a number when its subtype is a numeric one
    // (bignum or rational). Strings, vectors, pairs, etc. are also HEAP_PTR but
    // are NOT numbers — treating them as numbers sent them down the double path
    // where extractAsDouble coerces them to 0.0, so (= "a" 3) wrongly returned
    // #f instead of raising. Read the subtype via a select-guarded address so a
    // non-heap operand never dereferences a garbage pointer.
    //
    // The sentinel byte MUST be an entry-block alloca: compare() is frequently
    // codegen'd inside a loop body (e.g. (>= j N) in a hot do-loop), and an
    // alloca in the loop body re-allocates every iteration → stack overflow.
    // Hoisting it to the entry block allocates exactly once per function.
    llvm::Function* cmp_fn = ctx_.builder().GetInsertBlock()->getParent();
    llvm::IRBuilder<> entry_builder(&cmp_fn->getEntryBlock(),
                                    cmp_fn->getEntryBlock().begin());
    llvm::Value* nh_dummy = entry_builder.CreateAlloca(ctx_.int8Type(), nullptr, "nh_dummy");
    // 0xFF is not a valid numeric subtype, so a non-heap operand reads a
    // non-numeric sentinel and is correctly rejected.
    entry_builder.CreateStore(llvm::ConstantInt::get(ctx_.int8Type(), 0xFF), nh_dummy);
    auto numericHeap = [&](llvm::Value* tagged, llvm::Value* is_heap) -> llvm::Value* {
        auto& b = ctx_.builder();
        llvm::Value* ptr = tagged_.unpackPtr(tagged);
        llvm::Value* hdr = b.CreateGEP(ctx_.int8Type(), ptr,
            llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        llvm::Value* addr = b.CreateSelect(is_heap, hdr, nh_dummy);
        llvm::Value* sub = b.CreateLoad(ctx_.int8Type(), addr, "nh_subtype");
        llvm::Value* is_bn = b.CreateICmpEQ(sub,
            llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_BIGNUM));
        llvm::Value* is_rat = b.CreateICmpEQ(sub,
            llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_RATIONAL));
        // ESH-0194 (P9): a Taylor tower (HEAP_SUBTYPE_TAYLOR) is a number too —
        // comparisons on a tower compare its primal coefficient c[0] (see
        // extractAsDouble's ead_taylor_bb below), which is what lets a
        // data-dependent `(if (> x 0) ...)` branch on a differentiated
        // variable instead of raising "expected number, got heap-object".
        llvm::Value* is_twr = b.CreateICmpEQ(sub,
            llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TAYLOR));
        return b.CreateAnd(is_heap, b.CreateOr(b.CreateOr(is_bn, is_rat), is_twr));
    };
    llvm::Value* left_is_numeric_heap = numericHeap(left, left_is_heap);
    llvm::Value* right_is_numeric_heap = numericHeap(right, right_is_heap);

    llvm::Value* left_is_number = ctx_.builder().CreateOr(
        ctx_.builder().CreateOr(
            ctx_.builder().CreateOr(
                ctx_.builder().CreateOr(left_is_double, left_is_int),
                ctx_.builder().CreateOr(
                    ctx_.builder().CreateOr(left_is_numeric_heap, left_is_callable),
                    left_is_i128)),
            left_is_char),
        left_is_dual);
    llvm::Value* right_is_number = ctx_.builder().CreateOr(
        ctx_.builder().CreateOr(
            ctx_.builder().CreateOr(
                ctx_.builder().CreateOr(right_is_double, right_is_int),
                ctx_.builder().CreateOr(
                    ctx_.builder().CreateOr(right_is_numeric_heap, right_is_callable),
                    right_is_i128)),
            right_is_char),
        right_is_dual);
    llvm::Value* both_numbers = ctx_.builder().CreateAnd(left_is_number, right_is_number);

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* type_error_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_type_error", func);
    llvm::BasicBlock* numeric_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_numeric", func);
    llvm::BasicBlock* check_i128 = llvm::BasicBlock::Create(ctx_.context(), "cmp_check_i128", func);
    llvm::BasicBlock* i128_cmp_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_i128", func);
    llvm::BasicBlock* check_bignum = llvm::BasicBlock::Create(ctx_.context(), "cmp_check_bn", func);
    llvm::BasicBlock* bn_cmp_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_bn", func);
    llvm::BasicBlock* check_rational = llvm::BasicBlock::Create(ctx_.context(), "cmp_check_rat", func);
    llvm::BasicBlock* rational_cmp_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_rat", func);
    llvm::BasicBlock* check_double = llvm::BasicBlock::Create(ctx_.context(), "cmp_check_dbl", func);
    llvm::BasicBlock* dbl_cmp_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_dbl", func);
    llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "cmp_int", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "cmp_merge", func);

    // R7RS: Error if not both numbers
    ctx_.builder().CreateCondBr(both_numbers, numeric_path, type_error_path);

    // Type error path — emit "Type error in <op>: expected number, got <actual>"
    // using eshkol_type_error_with_operand so the user sees the concrete
    // operand type rather than guessing which side was wrong. Pick the side
    // that's NOT a number; if both are non-number, prefer the left (so the
    // error is deterministic).
    ctx_.builder().SetInsertPoint(type_error_path);
    std::string op_name = (operation == "eq") ? "=" :
                          (operation == "lt") ? "<" :
                          (operation == "gt") ? ">" :
                          (operation == "le") ? "<=" : ">=";
    // Choose the operand to report: the left side if it's not numeric,
    // else the right side. Both are guaranteed non-numeric for at least
    // one branch since both_numbers is false here.
    llvm::Value* offending = ctx_.builder().CreateSelect(left_is_number, right, left, "cmp_offending");
    emitOperandTypeError(op_name.c_str(), "number", offending);
    llvm::Value* error_result = tagged_.packBool(ctx_.builder().getFalse());
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* error_exit = ctx_.builder().GetInsertBlock();

    // Numeric path: AD CARRIERS ARE TESTED BEFORE THE NUMERIC TOWER
    // (ESH-0410 pattern, mirrored from add/sub/mul/div/pow/min/max — see the
    // comment in ArithmeticCodegen::add). A forward-mode dual number, a
    // Taylor tower, or a reverse-mode AD node (CALLABLE) is a DIFFERENTIATION
    // CARRIER that *contains* a number; it is not a peer of the numeric-tower
    // subtypes. Testing bignum/rational first let a single exact operand
    // steal the dispatch from a live carrier: in `(< (- t c) w)` with `w`
    // bound to the exact rational 2/5, the rational check matched on `w`,
    // and emitRationalCompareCall read the CARRIER's raw heap-pointer bits
    // as if they were a rational operand instead of extracting its primal —
    // so every conditional branching on a differentiand's comparison
    // silently took the wrong side and `derivative`/`derivative-n`/`taylor`
    // answered 0 (SW-158). Route any AD carrier straight to the primal-based
    // double path (extractAsDouble already handles all three carrier kinds)
    // before ever asking whether the OTHER operand is an i128, a bignum or a
    // rational.
    ctx_.builder().SetInsertPoint(numeric_path);
    int cmp_op = (operation == "lt") ? 0 :
                 (operation == "gt") ? 1 :
                 (operation == "eq") ? 2 :
                 (operation == "le") ? 3 : 4;
    int i128_cmp_op = (operation == "eq") ? 0 :
                      (operation == "lt") ? 1 :
                      (operation == "gt") ? 2 :
                      (operation == "le") ? 3 : 4;
    llvm::Value* any_taylor = emitIsTaylorCheck(left, right);
    llvm::Value* any_ad_carrier = ctx_.builder().CreateOr(
        ctx_.builder().CreateOr(any_dual, any_callable), any_taylor);
    ctx_.builder().CreateCondBr(any_ad_carrier, dbl_cmp_path, check_i128);

    // i128 is a distinct numeric domain and takes precedence over the ordinary
    // tower whenever either operand carries the i128 subtype — but only once
    // the carrier check above has established that neither operand is a live
    // differentiand (an i128 vs. carrier comparison must still act on the
    // carrier's primal, not on the carrier's raw bits).
    ctx_.builder().SetInsertPoint(check_i128);
    llvm::Value* any_i128 = ctx_.builder().CreateOr(left_is_i128, right_is_i128);
    ctx_.builder().CreateCondBr(any_i128, i128_cmp_path, check_bignum);

    ctx_.builder().SetInsertPoint(i128_cmp_path);
    llvm::Value* i128_cmp = emitI128CompareI1(left, right, i128_cmp_op);
    llvm::Value* i128_cmp_result = tagged_.packBool(i128_cmp);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* i128_cmp_exit = ctx_.builder().GetInsertBlock();

    // Check for bignum via runtime (only non-carrier, non-i128 operands reach here)
    ctx_.builder().SetInsertPoint(check_bignum);
    llvm::Value* any_bignum = emitIsBignumCheck(left, right);
    ctx_.builder().CreateCondBr(any_bignum, bn_cmp_path, check_rational);

    // Bignum comparison via runtime dispatch (handles all bignum combinations)
    ctx_.builder().SetInsertPoint(bn_cmp_path);
    llvm::Value* bn_cmp_result = emitBignumCompareCall(left, right, cmp_op);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* bn_cmp_exit = ctx_.builder().GetInsertBlock();

    // Check for rational operands (must come before double since rationals are HEAP_PTR)
    ctx_.builder().SetInsertPoint(check_rational);
    llvm::Value* any_rational = emitIsRationalCheck(left, right);
    ctx_.builder().CreateCondBr(any_rational, rational_cmp_path, check_double);

    // Rational comparison via runtime dispatch (handles int/rational mixed operands)
    ctx_.builder().SetInsertPoint(rational_cmp_path);
    llvm::Value* rat_cmp_result = emitRationalCompareCall(left, right, cmp_op);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* rational_cmp_exit = ctx_.builder().GetInsertBlock();

    // Check for plain double operands. AD carriers (dual/taylor/callable)
    // were already peeled off above, so only a genuine DOUBLE reaches the
    // double path here; anything else falls through to the exact-int path.
    ctx_.builder().SetInsertPoint(check_double);
    ctx_.builder().CreateCondBr(any_double, dbl_cmp_path, int_path);

    // Double comparison: use extractAsDouble which handles DOUBLE, INT64, HEAP_PTR, and AD nodes
    ctx_.builder().SetInsertPoint(dbl_cmp_path);
    llvm::Value* left_double = extractAsDouble(left);
    llvm::Value* right_double = extractAsDouble(right);
    llvm::Value* double_cmp = nullptr;
    if (operation == "lt")      double_cmp = ctx_.builder().CreateFCmpOLT(left_double, right_double);
    else if (operation == "gt") double_cmp = ctx_.builder().CreateFCmpOGT(left_double, right_double);
    else if (operation == "eq") double_cmp = ctx_.builder().CreateFCmpOEQ(left_double, right_double);
    else if (operation == "le") double_cmp = ctx_.builder().CreateFCmpOLE(left_double, right_double);
    else if (operation == "ge") double_cmp = ctx_.builder().CreateFCmpOGE(left_double, right_double);
    llvm::Value* tagged_double_result = tagged_.packBool(double_cmp);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* double_exit = ctx_.builder().GetInsertBlock();

    // Int path: compare as int64
    ctx_.builder().SetInsertPoint(int_path);
    llvm::Value* left_int = tagged_.unpackInt64(left);
    llvm::Value* right_int = tagged_.unpackInt64(right);
    llvm::Value* int_cmp = nullptr;
    if (operation == "lt")      int_cmp = ctx_.builder().CreateICmpSLT(left_int, right_int);
    else if (operation == "gt") int_cmp = ctx_.builder().CreateICmpSGT(left_int, right_int);
    else if (operation == "eq") int_cmp = ctx_.builder().CreateICmpEQ(left_int, right_int);
    else if (operation == "le") int_cmp = ctx_.builder().CreateICmpSLE(left_int, right_int);
    else if (operation == "ge") int_cmp = ctx_.builder().CreateICmpSGE(left_int, right_int);
    llvm::Value* tagged_int_result = tagged_.packBool(int_cmp);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    // Merge results
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 6);
    result_phi->addIncoming(i128_cmp_result, i128_cmp_exit);
    result_phi->addIncoming(error_result, error_exit);
    result_phi->addIncoming(bn_cmp_result, bn_cmp_exit);
    result_phi->addIncoming(rat_cmp_result, rational_cmp_exit);
    result_phi->addIncoming(tagged_double_result, double_exit);
    result_phi->addIncoming(tagged_int_result, int_exit);

    return result_phi;
}

// === Power Function ===

/**
 * @brief Polymorphic Scheme `expt`/power operation.
 *
 * Dispatches through withADBinaryDispatch for reverse-mode AD nodes (after
 * freezing reverse-tape operands to jets per ESH-0093), then intercepts
 * Taylor-tower operands, then dual-number operands (via `autodiff_.dualPow`).
 * When both the base and exponent are exact (int64 or bignum base, int64
 * exponent), routes to `eshkol_bignum_pow_tagged`, which preserves R7RS
 * exactness for both non-negative exponents (exact integer result) and
 * negative exponents (exact rational result), falling back to an inexact
 * double only on overflow. Otherwise computes a standard double `pow`.
 *
 * @param base Tagged base operand.
 * @param exponent Tagged exponent operand.
 * @return Tagged value holding the result (exact int/bignum/rational, or
 *         inexact double).
 */
llvm::Value* ArithmeticCodegen::pow(llvm::Value* base, llvm::Value* exponent) {
    if (!base || !exponent) {
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }


    // ESH-0093: see add() — freeze reverse-tape operands to jets inside
    // forward-mode AD.
    base = autodiff_.maybeJetLiftTapeOperand(base);
    exponent = autodiff_.maybeJetLiftTapeOperand(exponent);
    return withADBinaryDispatch(base, exponent, 10 /*AD_NODE_POW*/, [&]() -> llvm::Value* {
      // SW-211: a complex operand with a derivative in play takes the complex
      // carrier formula, the same facility complex + - * / use; the plain
      // kernel below reads the primals and would drop the derivative.
      return withComplexCarrierDispatch(base, exponent, '^', [&]() -> llvm::Value* {
        // Re-extract types inside lambda
        llvm::Value* base_type = tagged_.getType(base);
        llvm::Value* exp_type = tagged_.getType(exponent);
        llvm::Value* base_base = tagged_.getBaseType(base_type);
        llvm::Value* exp_base = tagged_.getBaseType(exp_type);

        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "pow_dual", func);
        llvm::BasicBlock* check_exact = llvm::BasicBlock::Create(ctx_.context(), "pow_check_exact", func);
        llvm::BasicBlock* exact_path = llvm::BasicBlock::Create(ctx_.context(), "pow_exact", func);
        llvm::BasicBlock* regular_path = llvm::BasicBlock::Create(ctx_.context(), "pow_regular", func);
        llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "pow_merge", func);

        // ESH-0186: intercept Taylor towers before the exact/bignum-pow path.
        llvm::BasicBlock* pow_taylor = llvm::BasicBlock::Create(ctx_.context(), "pow_taylor", func);
        llvm::BasicBlock* pow_after_taylor = llvm::BasicBlock::Create(ctx_.context(), "pow_after_taylor", func);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(base, exponent), pow_taylor, pow_after_taylor);
        ctx_.builder().SetInsertPoint(pow_taylor);
        llvm::Value* pow_twr = emitTaylorBinaryCall(base, exponent, eshkol_taylor_binary_opcode("pow"));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* pow_twr_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(pow_after_taylor);

        // Task #113 — complex `expt`, on the same footing as complex +/-/*//.
        //
        // The complex case used to live in llvm_codegen.cpp's `expt` branch,
        // where it tested only the BASE and then read the exponent with
        // extractDoubleFromTagged: `(expt i i)` reinterpreted the exponent's
        // heap pointer and returned 1 instead of e^(-pi/2). Promoting both
        // operands and calling the shared runtime handles every mixture —
        // complex base, complex exponent, or both — with one branch.
        llvm::BasicBlock* pow_complex = llvm::BasicBlock::Create(ctx_.context(), "pow_complex", func);
        llvm::BasicBlock* pow_after_complex = llvm::BasicBlock::Create(ctx_.context(), "pow_after_complex", func);
        llvm::Value* pow_base_is_cpx = ctx_.builder().CreateICmpEQ(base_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        llvm::Value* pow_exp_is_cpx = ctx_.builder().CreateICmpEQ(exp_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX));
        ctx_.builder().CreateCondBr(
            ctx_.builder().CreateOr(pow_base_is_cpx, pow_exp_is_cpx),
            pow_complex, pow_after_complex);
        ctx_.builder().SetInsertPoint(pow_complex);
        llvm::Value* pow_base_z = convertToComplex(base, pow_base_is_cpx, base_base);
        llvm::Value* pow_exp_z = convertToComplex(exponent, pow_exp_is_cpx, exp_base);
        llvm::Value* pow_cpx = complex_.packComplexToTagged(
            complex_.complexPow(pow_base_z, pow_exp_z));
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* pow_cpx_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().SetInsertPoint(pow_after_complex);

        // Check for dual numbers
        llvm::Value* base_is_dual = ctx_.builder().CreateICmpEQ(base_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* exp_is_dual = ctx_.builder().CreateICmpEQ(exp_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(base_is_dual, exp_is_dual);
        ctx_.builder().CreateCondBr(any_dual, dual_path, check_exact);

        // Dual number path
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* base_is_double = ctx_.builder().CreateICmpEQ(base_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* exp_is_double = ctx_.builder().CreateICmpEQ(exp_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* base_dual = convertToDual(base, base_is_dual, base_is_double);
        llvm::Value* exp_dual = convertToDual(exponent, exp_is_dual, exp_is_double);
        llvm::Value* dual_result = autodiff_.dualPow(base_dual, exp_dual);
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(dual_result);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().CreateBr(merge);

        // Check if both operands are exact integers with non-negative exponent
        ctx_.builder().SetInsertPoint(check_exact);
        llvm::Value* base_is_int = ctx_.builder().CreateICmpEQ(base_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
        llvm::Value* base_is_heap = ctx_.builder().CreateICmpEQ(base_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* base_is_exact = ctx_.builder().CreateOr(base_is_int, base_is_heap);
        llvm::Value* exp_is_int = ctx_.builder().CreateICmpEQ(exp_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
        // R7RS exactness preservation for integer exponentiation. We route to
        // the exact runtime whenever both operands are exact integers,
        // REGARDLESS of the exponent's sign:
        //   * non-negative exponent -> exact integer (int64 / bignum)
        //   * negative exponent     -> exact rational 1/base^|n|  (e.g. 2^-2 = 1/4)
        // eshkol_bignum_pow_tagged owns the sign discipline and the rational
        // construction; it falls back to an inexact double only on overflow.
        llvm::Value* use_exact = ctx_.builder().CreateAnd(base_is_exact, exp_is_int);

        // MS-05 / SW-167: a FRACTIONAL exact rational exponent (denominator
        // > 1, e.g. `(expt 4 1/2)`, `(expt 8 2/3)`) is not caught by
        // use_exact above (exp_is_int is false for it) and used to fall
        // straight through to the inexact double `regular_path` below --
        // R7RS 6.2.6 requires an exact result whenever the exact root
        // exists. Route base_is_exact && exponent-is-rational to a second
        // exact runtime (eshkol_exact_rational_pow_tagged) that attempts the
        // exact n-th root and only then falls back to double pow(). This
        // check is gated on base_is_exact so a non-exact base skips straight
        // to regular_path without touching the exponent's heap subtype.
        llvm::BasicBlock* check_rational_exp = llvm::BasicBlock::Create(ctx_.context(), "pow_check_rational_exp", func);
        llvm::BasicBlock* rational_exp_path = llvm::BasicBlock::Create(ctx_.context(), "pow_rational_exp", func);
        ctx_.builder().CreateCondBr(use_exact, exact_path, check_rational_exp);

        // Exact integer exponentiation via runtime
        ctx_.builder().SetInsertPoint(exact_path);
        llvm::Value* arena = getArenaPtr(ctx_);
        llvm::Value* base_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        llvm::Value* exp_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        llvm::Value* result_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        ctx_.builder().CreateStore(base, base_alloca);
        ctx_.builder().CreateStore(exponent, exp_alloca);

        llvm::FunctionType* pow_tagged_type = llvm::FunctionType::get(
            ctx_.builder().getVoidTy(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()},
            false);
        llvm::FunctionCallee pow_tagged_fn = ctx_.module().getOrInsertFunction(
            "eshkol_bignum_pow_tagged", pow_tagged_type);
        ctx_.builder().CreateCall(pow_tagged_fn, {arena, base_alloca, exp_alloca, result_alloca});

        llvm::Value* exact_result = ctx_.builder().CreateLoad(ctx_.taggedValueType(), result_alloca);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* exact_exit = ctx_.builder().GetInsertBlock();

        // Check whether the exponent is a rational HEAP_PTR (fractional,
        // since an integer-valued exponent is always normalized to INT64 —
        // see eshkol_rational_t's invariant in rational.h).
        ctx_.builder().SetInsertPoint(check_rational_exp);
        llvm::Value* exp_is_heap = ctx_.builder().CreateICmpEQ(exp_base,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
        llvm::Value* maybe_rational_exp = ctx_.builder().CreateAnd(base_is_exact, exp_is_heap);
        llvm::BasicBlock* rational_exp_subtype_check = llvm::BasicBlock::Create(ctx_.context(), "pow_rational_exp_subtype", func);
        ctx_.builder().CreateCondBr(maybe_rational_exp, rational_exp_subtype_check, regular_path);

        ctx_.builder().SetInsertPoint(rational_exp_subtype_check);
        llvm::Value* exp_heap_ptr = tagged_.unpackPtr(exponent);
        llvm::Value* exp_header_ptr = ctx_.builder().CreateGEP(
            ctx_.int8Type(), exp_heap_ptr, llvm::ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
        llvm::Value* exp_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), exp_header_ptr, "pow_exp_heap_subtype");
        llvm::Value* exp_is_rational = ctx_.builder().CreateICmpEQ(exp_subtype,
            llvm::ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_RATIONAL));
        ctx_.builder().CreateCondBr(exp_is_rational, rational_exp_path, regular_path);

        // Exact fractional-exponent path via runtime (MS-05 / SW-167).
        ctx_.builder().SetInsertPoint(rational_exp_path);
        llvm::Value* rexp_base_dbl = extractAsDouble(base);
        llvm::Value* rexp_exp_dbl = extractAsDouble(exponent);
        llvm::Function* rexp_pow_func = eshkol::libm_codegen::binary(
            ctx_.module(), "pow", ctx_.doubleType());
        llvm::Value* rexp_fallback = ctx_.builder().CreateCall(rexp_pow_func,
            {rexp_base_dbl, rexp_exp_dbl}, "rexp_pow_fallback");
        llvm::Value* rexp_arena = getArenaPtr(ctx_);
        llvm::Value* rexp_base_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        llvm::Value* rexp_exp_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        llvm::Value* rexp_result_alloca = ctx_.builder().CreateAlloca(ctx_.taggedValueType());
        ctx_.builder().CreateStore(base, rexp_base_alloca);
        ctx_.builder().CreateStore(exponent, rexp_exp_alloca);
        llvm::FunctionType* rexp_pow_tagged_type = llvm::FunctionType::get(
            ctx_.builder().getVoidTy(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.doubleType(), ctx_.ptrType()},
            false);
        llvm::FunctionCallee rexp_pow_tagged_fn = ctx_.module().getOrInsertFunction(
            "eshkol_exact_rational_pow_tagged", rexp_pow_tagged_type);
        ctx_.builder().CreateCall(rexp_pow_tagged_fn,
            {rexp_arena, rexp_base_alloca, rexp_exp_alloca, rexp_fallback, rexp_result_alloca});
        llvm::Value* rational_exp_result = ctx_.builder().CreateLoad(ctx_.taggedValueType(), rexp_result_alloca);
        ctx_.builder().CreateBr(merge);
        llvm::BasicBlock* rational_exp_exit = ctx_.builder().GetInsertBlock();

        // Regular path - standard pow (double)
        ctx_.builder().SetInsertPoint(regular_path);
        llvm::Value* base_dbl = extractAsDouble(base);
        llvm::Value* exp_dbl = extractAsDouble(exponent);

        llvm::Function* pow_func = eshkol::libm_codegen::binary(
            ctx_.module(), "pow", ctx_.doubleType());

        llvm::Value* result = ctx_.builder().CreateCall(pow_func, {base_dbl, exp_dbl}, "pow_result");
        llvm::Value* regular_tagged = tagged_.packDouble(result);
        llvm::BasicBlock* regular_exit = ctx_.builder().GetInsertBlock();
        ctx_.builder().CreateBr(merge);

        // Merge paths
        ctx_.builder().SetInsertPoint(merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 6, "pow_result");
        phi->addIncoming(pow_twr, pow_twr_exit);
        phi->addIncoming(pow_cpx, pow_cpx_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(exact_result, exact_exit);
        phi->addIncoming(rational_exp_result, rational_exp_exit);
        phi->addIncoming(regular_tagged, regular_exit);

        return phi;
      });
    });
}

// === Min/Max Functions ===

/**
 * @brief Polymorphic Scheme `min`.
 *
 * Dispatches through withADBinaryDispatch for AD nodes. If either operand is
 * a forward-mode dual number, converts both to duals and selects the one
 * with the lesser primal (propagating derivatives, since a scalar leaking
 * out would break downstream AD code expecting a dual struct). Otherwise
 * uses an exact bignum comparison (op 0 = lt) when either operand is a
 * bignum, else compares extracted doubles, and returns whichever original
 * tagged operand (left or right) was selected -- the value itself is never
 * recomputed, only picked.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return Whichever of `left`/`right` (or its dual-promoted form) is smaller.
 */
llvm::Value* ArithmeticCodegen::min(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in min (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }


    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withADBinaryDispatch(left, right, 45 /*AD_NODE_MIN*/, [&]() -> llvm::Value* {
        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* taylor_check = llvm::BasicBlock::Create(ctx_.context(), "min_taylor_check", func);
        llvm::BasicBlock* taylor_path = llvm::BasicBlock::Create(ctx_.context(), "min_taylor", func);
        llvm::BasicBlock* dual_check = llvm::BasicBlock::Create(ctx_.context(), "min_dual_check", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "min_dual", func);
        llvm::BasicBlock* bn_path = llvm::BasicBlock::Create(ctx_.context(), "min_bn", func);
        llvm::BasicBlock* pick_left = llvm::BasicBlock::Create(ctx_.context(), "min_left", func);
        llvm::BasicBlock* pick_right = llvm::BasicBlock::Create(ctx_.context(), "min_right", func);
        llvm::BasicBlock* min_merge = llvm::BasicBlock::Create(ctx_.context(), "min_merge", func);

        ctx_.builder().CreateBr(taylor_check);

        ctx_.builder().SetInsertPoint(taylor_check);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), taylor_path, dual_check);

        /* A Taylor carrier is a complete series. Select the carrier by its
         * primal coefficient; rebuilding a first-order dual here discards all
         * coefficients above c[1].
         *
         * SW-158: this test must also come BEFORE the bignum/rational tier
         * below — a tower is a HEAP_PTR, and if the OTHER operand is an exact
         * rational/bignum, emitExactFirstOrderingI1's rational/bignum tiers
         * would read the tower's raw heap-pointer bits as if they were that
         * operand kind instead of comparing primals. Whichever ORIGINAL tagged
         * operand wins is returned unchanged, so the tower structure the caller
         * may still need passes through intact. */
        ctx_.builder().SetInsertPoint(taylor_path);
        llvm::Value* min_order = emitTaylorOrderCall(left, right, 3); // le
        llvm::Value* min_pick_left = ctx_.builder().CreateICmpNE(
            min_order, llvm::ConstantInt::get(ctx_.int32Type(), 0));
        llvm::Value* min_taylor_result = ctx_.builder().CreateSelect(
            min_pick_left, left, right, "min_taylor_selected");
        ctx_.builder().CreateBr(min_merge);
        llvm::BasicBlock* taylor_exit = ctx_.builder().GetInsertBlock();

        // DUAL NUMBER PATH: forward-mode AD propagation.
        // If either operand is a dual, the result must also be a dual so
        // the AD harness can continue threading derivatives through the
        // expression that uses (min …) — otherwise a scalar leaking out
        // (when min selects the non-dual side) crashes downstream code
        // that expects a dual struct.
        ctx_.builder().SetInsertPoint(dual_check);
        llvm::Value* lbase = tagged_.getBaseType(tagged_.getType(left));
        llvm::Value* rbase = tagged_.getBaseType(tagged_.getType(right));
        llvm::Value* l_is_dual = ctx_.builder().CreateICmpEQ(lbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* r_is_dual = ctx_.builder().CreateICmpEQ(rbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(l_is_dual, r_is_dual);
        ctx_.builder().CreateCondBr(any_dual, dual_path, bn_path);

        // Dual path: convert both sides to dual structs (the non-dual one
        // gets a zero tangent), compare primals, pack the chosen dual.
        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* l_is_dbl_for_dual = ctx_.builder().CreateICmpEQ(lbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* r_is_dbl_for_dual = ctx_.builder().CreateICmpEQ(rbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* l_dual = convertToDual(left, l_is_dual, l_is_dbl_for_dual);
        llvm::Value* r_dual = convertToDual(right, r_is_dual, r_is_dbl_for_dual);
        llvm::Value* l_primal = ctx_.builder().CreateExtractValue(l_dual, {0}, "min_l_primal");
        llvm::Value* r_primal = ctx_.builder().CreateExtractValue(r_dual, {0}, "min_r_primal");
        llvm::Value* dual_is_le = ctx_.builder().CreateFCmpOLE(l_primal, r_primal, "min_dual_le");
        llvm::Value* chosen_dual = ctx_.builder().CreateSelect(dual_is_le, l_dual, r_dual, "min_chosen_dual");
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(chosen_dual);
        ctx_.builder().CreateBr(min_merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // SW-32: ONE exact-first ordering test, shared with the comparison
        // operators (emitExactFirstOrderingI1: bignum -> rational -> exact
        // int64 -> double).  This block used to be a private two-tier copy
        // that checked only for bignums, so a bignum-backed RATIONAL (a
        // HEAP_PTR with the RATIONAL subtype, never a bignum) and two exact
        // int64s past 2^53 both fell through to a double comparison in which
        // distinct values are indistinguishable -- and min disagreed with `<`
        // on the very same pair.
        ctx_.builder().SetInsertPoint(bn_path);
        llvm::Value* ord = emitExactFirstOrderingI1(left, right, 3); // le -> pick left
        ctx_.builder().CreateCondBr(ord, pick_left, pick_right);

        ctx_.builder().SetInsertPoint(pick_left);
        ctx_.builder().CreateBr(min_merge);
        llvm::BasicBlock* pick_left_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(pick_right);
        ctx_.builder().CreateBr(min_merge);
        llvm::BasicBlock* pick_right_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(min_merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "min_result");
        phi->addIncoming(min_taylor_result, taylor_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(left, pick_left_exit);
        phi->addIncoming(right, pick_right_exit);
        return phi;
    });
}

/**
 * @brief Polymorphic Scheme `max`.
 *
 * Mirrors min() (see its documentation for rationale): dual-number
 * propagation, exact bignum comparison (op 1 = gt) when applicable, else
 * comparison of extracted doubles, selecting whichever tagged operand is
 * larger.
 *
 * @param left Left tagged operand.
 * @param right Right tagged operand.
 * @return Whichever of `left`/`right` (or its dual-promoted form) is larger.
 */
llvm::Value* ArithmeticCodegen::max(llvm::Value* left, llvm::Value* right) {
    if (!left || !right) {
        eshkol_error("arithmetic: null operand in max (left=%p, right=%p)", (void*)left, (void*)right);
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }


    // ESH-0093: while a forward-mode derivative is live, reverse-tape AD nodes
    // entering scalar arithmetic are frozen to jets (with the active gradient
    // seed in e2) instead of being mis-recorded on the tape. No-op otherwise.
    left = autodiff_.maybeJetLiftTapeOperand(left);
    right = autodiff_.maybeJetLiftTapeOperand(right);
    return withADBinaryDispatch(left, right, 44 /*AD_NODE_MAX*/, [&]() -> llvm::Value* {
        llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* taylor_check = llvm::BasicBlock::Create(ctx_.context(), "max_taylor_check", func);
        llvm::BasicBlock* taylor_path = llvm::BasicBlock::Create(ctx_.context(), "max_taylor", func);
        llvm::BasicBlock* dual_check = llvm::BasicBlock::Create(ctx_.context(), "max_dual_check", func);
        llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "max_dual", func);
        llvm::BasicBlock* bn_path = llvm::BasicBlock::Create(ctx_.context(), "max_bn", func);
        llvm::BasicBlock* pick_left = llvm::BasicBlock::Create(ctx_.context(), "max_left", func);
        llvm::BasicBlock* pick_right = llvm::BasicBlock::Create(ctx_.context(), "max_right", func);
        llvm::BasicBlock* max_merge = llvm::BasicBlock::Create(ctx_.context(), "max_merge", func);

        ctx_.builder().CreateBr(taylor_check);

        ctx_.builder().SetInsertPoint(taylor_check);
        ctx_.builder().CreateCondBr(emitIsTaylorCheck(left, right), taylor_path, dual_check);

        /* Preserve the selected Taylor tower instead of reducing it to a
         * scalar/first-order dual. SW-158: see the matching comment in min()
         * — the tower must be peeled off before the bignum/rational tier so
         * the OTHER operand's exactness cannot steal the dispatch and misread
         * the tower's heap-pointer bits. */
        ctx_.builder().SetInsertPoint(taylor_path);
        llvm::Value* max_order = emitTaylorOrderCall(left, right, 4); // ge
        llvm::Value* max_pick_left = ctx_.builder().CreateICmpNE(
            max_order, llvm::ConstantInt::get(ctx_.int32Type(), 0));
        llvm::Value* max_taylor_result = ctx_.builder().CreateSelect(
            max_pick_left, left, right, "max_taylor_selected");
        ctx_.builder().CreateBr(max_merge);
        llvm::BasicBlock* taylor_exit = ctx_.builder().GetInsertBlock();

        // DUAL NUMBER PATH (mirrors min above).  See min for rationale.
        ctx_.builder().SetInsertPoint(dual_check);
        llvm::Value* lbase = tagged_.getBaseType(tagged_.getType(left));
        llvm::Value* rbase = tagged_.getBaseType(tagged_.getType(right));
        llvm::Value* l_is_dual = ctx_.builder().CreateICmpEQ(lbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* r_is_dual = ctx_.builder().CreateICmpEQ(rbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
        llvm::Value* any_dual = ctx_.builder().CreateOr(l_is_dual, r_is_dual);
        ctx_.builder().CreateCondBr(any_dual, dual_path, bn_path);

        ctx_.builder().SetInsertPoint(dual_path);
        llvm::Value* l_is_dbl_for_dual = ctx_.builder().CreateICmpEQ(lbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* r_is_dbl_for_dual = ctx_.builder().CreateICmpEQ(rbase,
            llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
        llvm::Value* l_dual = convertToDual(left, l_is_dual, l_is_dbl_for_dual);
        llvm::Value* r_dual = convertToDual(right, r_is_dual, r_is_dbl_for_dual);
        llvm::Value* l_primal = ctx_.builder().CreateExtractValue(l_dual, {0}, "max_l_primal");
        llvm::Value* r_primal = ctx_.builder().CreateExtractValue(r_dual, {0}, "max_r_primal");
        llvm::Value* dual_is_ge = ctx_.builder().CreateFCmpOGE(l_primal, r_primal, "max_dual_ge");
        llvm::Value* chosen_dual = ctx_.builder().CreateSelect(dual_is_ge, l_dual, r_dual, "max_chosen_dual");
        llvm::Value* dual_tagged = autodiff_.packDualToTagged(chosen_dual);
        ctx_.builder().CreateBr(max_merge);
        llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();

        // SW-32: ONE exact-first ordering test, shared with the comparison
        // operators (emitExactFirstOrderingI1: bignum -> rational -> exact
        // int64 -> double).  This block used to be a private two-tier copy
        // that checked only for bignums, so a bignum-backed RATIONAL (a
        // HEAP_PTR with the RATIONAL subtype, never a bignum) and two exact
        // int64s past 2^53 both fell through to a double comparison in which
        // distinct values are indistinguishable -- and max disagreed with `<`
        // on the very same pair.
        ctx_.builder().SetInsertPoint(bn_path);
        llvm::Value* ord = emitExactFirstOrderingI1(left, right, 4); // ge -> pick left
        ctx_.builder().CreateCondBr(ord, pick_left, pick_right);

        ctx_.builder().SetInsertPoint(pick_left);
        ctx_.builder().CreateBr(max_merge);
        llvm::BasicBlock* pick_left_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(pick_right);
        ctx_.builder().CreateBr(max_merge);
        llvm::BasicBlock* pick_right_exit = ctx_.builder().GetInsertBlock();

        ctx_.builder().SetInsertPoint(max_merge);
        llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "max_result");
        phi->addIncoming(max_taylor_result, taylor_exit);
        phi->addIncoming(dual_tagged, dual_exit);
        phi->addIncoming(left, pick_left_exit);
        phi->addIncoming(right, pick_right_exit);
        return phi;
    });
}

// === Remainder Function ===

/**
 * @brief Polymorphic Scheme `remainder` (truncated remainder, sign of dividend).
 *
 * If either operand is a forward-mode dual number, computes the primal via
 * `frem` and propagates the dividend's tangent (truncated remainder is
 * piecewise-linear with slope 1 in the dividend between discontinuities,
 * matching modulo/fmod's derivative shape); the 2nd-order dual slots are
 * zeroed. Otherwise dispatches to the bignum runtime (op 6) when either
 * operand is a bignum, else computes `srem` for int64 operands (guarding the
 * INT64_MIN/-1 undefined-behavior case by sanitizing the divisor to 1) or
 * `frem` (== C `fmod`, the TRUNCATED remainder — NOT C's IEEE-754
 * round-to-nearest `remainder()`) for doubles, and raises a divide-by-zero
 * exception on a zero int64 divisor.
 *
 * @param dividend Tagged dividend.
 * @param divisor Tagged divisor.
 * @return Tagged remainder result (dual, bignum, int64, or double).
 */
llvm::Value* ArithmeticCodegen::remainder(llvm::Value* dividend, llvm::Value* divisor) {
    if (!dividend || !divisor) {
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // Extract type information
    llvm::Value* dividend_type = tagged_.getType(dividend);
    llvm::Value* divisor_type = tagged_.getType(divisor);

    llvm::Value* dividend_base = tagged_.getBaseType(dividend_type);
    llvm::Value* divisor_base = tagged_.getBaseType(divisor_type);

    // DUAL NUMBER FAST PATH (forward-mode AD): truncated remainder is
    // piecewise linear with slope 1 in the dividend between
    // discontinuities — same shape as modulo/fmod. Propagate the
    // dividend's tangent.
    llvm::Value* dividend_is_dual = ctx_.builder().CreateICmpEQ(dividend_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* divisor_is_dual = ctx_.builder().CreateICmpEQ(divisor_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* any_dual_rem = ctx_.builder().CreateOr(dividend_is_dual, divisor_is_dual);

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* dual_rem_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_dual", func);
    llvm::BasicBlock* normal_rem_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_normal", func);
    llvm::BasicBlock* outer_rem_merge = llvm::BasicBlock::Create(ctx_.context(), "rem_outer_merge", func);
    ctx_.builder().CreateCondBr(any_dual_rem, dual_rem_bb, normal_rem_bb);

    ctx_.builder().SetInsertPoint(dual_rem_bb);
    llvm::Value* rem_l_primal = extractAsDouble(dividend);
    llvm::Value* rem_r_primal = extractAsDouble(divisor);
    llvm::Value* rem_primal = ctx_.builder().CreateFRem(rem_l_primal, rem_r_primal, "rem_dual_primal");
    llvm::Value* rem_l_dbl_for_dual = ctx_.builder().CreateICmpEQ(dividend_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    llvm::Value* rem_l_dual = convertToDual(dividend, dividend_is_dual, rem_l_dbl_for_dual);
    llvm::Value* rem_l_tangent = ctx_.builder().CreateExtractValue(rem_l_dual, {1}, "rem_l_tangent");
    llvm::Value* rem_result_dual = llvm::ConstantAggregateZero::get(ctx_.dualNumberType()) /* ESH-0117: zero-fills fields 4-7 (ep-deriv jet) */;
    llvm::Value* rem_zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    rem_result_dual = ctx_.builder().CreateInsertValue(rem_result_dual, rem_primal, {0});
    rem_result_dual = ctx_.builder().CreateInsertValue(rem_result_dual, rem_l_tangent, {1});
    // 2nd-order dual: zero the e2 / e1e2 slots (avoid poison).
    rem_result_dual = ctx_.builder().CreateInsertValue(rem_result_dual, rem_zero, {2});
    rem_result_dual = ctx_.builder().CreateInsertValue(rem_result_dual, rem_zero, {3});
    llvm::Value* rem_dual_tagged = autodiff_.packDualToTagged(rem_result_dual);
    llvm::BasicBlock* dual_rem_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(outer_rem_merge);

    ctx_.builder().SetInsertPoint(normal_rem_bb);

    // Check operand types
    llvm::Value* dividend_is_int = ctx_.builder().CreateICmpEQ(dividend_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* divisor_is_int = ctx_.builder().CreateICmpEQ(divisor_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* both_int = ctx_.builder().CreateAnd(dividend_is_int, divisor_is_int);

    llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "rem_i128", func);
    llvm::BasicBlock* check_i128_path = llvm::BasicBlock::Create(ctx_.context(), "rem_check_i128", func);
    llvm::BasicBlock* bn_path = llvm::BasicBlock::Create(ctx_.context(), "rem_bn", func);
    llvm::BasicBlock* scalar_path = llvm::BasicBlock::Create(ctx_.context(), "rem_scalar", func);
    llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "rem_int", func);
    llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "rem_double", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "rem_merge", func);

    llvm::Value* any_i128 = emitIsI128Check(dividend, divisor);
    ctx_.builder().CreateCondBr(any_i128, i128_path, check_i128_path);

    ctx_.builder().SetInsertPoint(i128_path);
    llvm::Value* i128_rem_tagged = emitI128BinaryCall(dividend, divisor, 4);
    llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(merge);

    ctx_.builder().SetInsertPoint(check_i128_path);
    llvm::Value* any_bignum = emitIsBignumCheck(dividend, divisor);
    ctx_.builder().CreateCondBr(any_bignum, bn_path, scalar_path);

    ctx_.builder().SetInsertPoint(bn_path);
    llvm::Value* bn_rem_tagged = emitBignumBinaryCall(dividend, divisor, 6);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* bn_exit = ctx_.builder().GetInsertBlock();

    // Scalar path: existing int64/double dispatch
    ctx_.builder().SetInsertPoint(scalar_path);
    ctx_.builder().CreateCondBr(both_int, int_path, double_path);

    // Integer path: use srem
    ctx_.builder().SetInsertPoint(int_path);
    llvm::Value* a_int = tagged_.unpackInt64(dividend);
    llvm::Value* b_int = tagged_.unpackInt64(divisor);

    // Check for division by zero in integer path
    llvm::Value* int_is_zero = ctx_.builder().CreateICmpEQ(b_int,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), "rem_zero_check");

    llvm::BasicBlock* int_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_int_zero", func);
    llvm::BasicBlock* int_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_int_safe", func);

    ctx_.builder().CreateCondBr(int_is_zero, int_zero_bb, int_safe_bb);

    // Division by zero path - raise exception
    ctx_.builder().SetInsertPoint(int_zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();

    // Safe integer remainder
    ctx_.builder().SetInsertPoint(int_safe_bb);
    // Audit M4 (P0): INT64_MIN % -1 is undefined behavior in LLVM (SIGFPE on
    // x86). The mathematical remainder is 0, and SRem(x, 1) == 0, so sanitize
    // the divisor to 1 in exactly that case — no UB op is ever emitted and the
    // result is correct. All other inputs are unchanged.
    {
        llvm::Value* rem_is_min = ctx_.builder().CreateICmpEQ(a_int,
            llvm::ConstantInt::get(ctx_.int64Type(), INT64_MIN));
        llvm::Value* rem_is_neg1 = ctx_.builder().CreateICmpEQ(b_int,
            llvm::ConstantInt::get(ctx_.int64Type(), -1));
        b_int = ctx_.builder().CreateSelect(
            ctx_.builder().CreateAnd(rem_is_min, rem_is_neg1),
            llvm::ConstantInt::get(ctx_.int64Type(), 1), b_int);
    }
    llvm::Value* int_result = ctx_.builder().CreateSRem(a_int, b_int, "srem_result");
    llvm::Value* int_tagged = tagged_.packInt64(int_result, true);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    // Double path: TRUNCATED remainder (R7RS 6.2.6 `remainder` /
    // `truncate-remainder`: the result has the same sign as the DIVIDEND).
    //
    // This used to call the C library's `remainder()`, which is IEEE-754
    // round-to-NEAREST remainder — a different function: remainder(5.5, 2.0)
    // is -0.5 (5.5 - 2.0*3) whereas the truncated remainder is 1.5
    // (5.5 - 2.0*2). It is also wrong on INTEGRAL flonums, which R7RS
    // requires to behave like integers: remainder(7.0, 2.0) is -1.0 but
    // (remainder 7 2) is 1. `frem` is exactly C's `fmod` — truncated — and
    // matches the int64 SRem path above.
    ctx_.builder().SetInsertPoint(double_path);
    llvm::Value* a_dbl = extractAsDouble(dividend);
    llvm::Value* b_dbl = extractAsDouble(divisor);

    // R7RS 6.2.6: "it is an error if n2 is zero". The int64 path above raises,
    // `modulo` raises on both of its paths, and `quotient` raises on both of
    // its paths, so this one did too little: `frem(x, 0.0)` is +nan.0, which
    // means (remainder 5.5 0.0) answered a NUMBER while the exact
    // (remainder 5 0) raised. One divisor test, one behaviour, whatever the
    // representation.
    llvm::BasicBlock* dbl_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_dbl_zero", func);
    llvm::BasicBlock* dbl_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "rem_dbl_safe", func);
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateFCmpOEQ(b_dbl, llvm::ConstantFP::get(ctx_.doubleType(), 0.0),
                                     "rem_dbl_zero_check"),
        dbl_zero_bb, dbl_safe_bb);
    ctx_.builder().SetInsertPoint(dbl_zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();

    ctx_.builder().SetInsertPoint(dbl_safe_bb);
    llvm::Value* dbl_result = ctx_.builder().CreateFRem(a_dbl, b_dbl, "rem_fmod_result");
    llvm::Value* dbl_tagged = tagged_.packDouble(dbl_result);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* dbl_exit = ctx_.builder().GetInsertBlock();

    // Merge (bn / int / double).
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "remainder_result");
    phi->addIncoming(i128_rem_tagged, i128_exit);
    phi->addIncoming(bn_rem_tagged, bn_exit);
    phi->addIncoming(int_tagged, int_exit);
    phi->addIncoming(dbl_tagged, dbl_exit);
    llvm::BasicBlock* normal_rem_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(outer_rem_merge);

    // Outer merge (dual vs normal).
    ctx_.builder().SetInsertPoint(outer_rem_merge);
    llvm::PHINode* outer_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "remainder_outer");
    outer_phi->addIncoming(rem_dual_tagged, dual_rem_exit);
    outer_phi->addIncoming(phi, normal_rem_exit);
    return outer_phi;
}

// === Quotient Function ===

/**
 * @brief Polymorphic Scheme `quotient` (truncated division).
 *
 * If either operand is a forward-mode dual number, computes the truncated
 * primal quotient via `fdiv` + `trunc` with a zero tangent (truncation is
 * piecewise-constant, so its derivative is zero almost everywhere).
 * Otherwise dispatches to the bignum runtime (op 5) when either operand is a
 * bignum, else computes `sdiv` for int64 operands (guarding the
 * INT64_MIN/-1 undefined-behavior case and raising a divide-by-zero
 * exception on a zero divisor) or, for doubles, divides and truncates then
 * clamps the result to the representable int64 range before `fptosi` (to
 * avoid undefined behavior on out-of-range conversion).
 *
 * @param dividend Tagged dividend.
 * @param divisor Tagged divisor.
 * @return Tagged int64 quotient (dual, bignum, or plain int64).
 */
llvm::Value* ArithmeticCodegen::quotient(llvm::Value* dividend, llvm::Value* divisor) {
    if (!dividend || !divisor) {
        return tagged_.packInt64(llvm::ConstantInt::get(ctx_.int64Type(), 0), true);
    }

    // Extract type information
    llvm::Value* dividend_type = tagged_.getType(dividend);
    llvm::Value* divisor_type = tagged_.getType(divisor);

    llvm::Value* dividend_base = tagged_.getBaseType(dividend_type);
    llvm::Value* divisor_base = tagged_.getBaseType(divisor_type);

    // DUAL NUMBER FAST PATH (forward-mode AD): quotient is integer
    // truncation — a piecewise-constant function of its inputs, so its
    // derivative is 0 almost everywhere. Without this branch, downstream
    // AD code crashes dereffing the int64 result as a dual struct.
    llvm::Value* dividend_is_dual = ctx_.builder().CreateICmpEQ(dividend_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* divisor_is_dual = ctx_.builder().CreateICmpEQ(divisor_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));
    llvm::Value* any_dual_quot = ctx_.builder().CreateOr(dividend_is_dual, divisor_is_dual);

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* dual_quot_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_dual", func);
    llvm::BasicBlock* normal_quot_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_normal", func);
    llvm::BasicBlock* outer_quot_merge = llvm::BasicBlock::Create(ctx_.context(), "quot_outer_merge", func);
    ctx_.builder().CreateCondBr(any_dual_quot, dual_quot_bb, normal_quot_bb);

    ctx_.builder().SetInsertPoint(dual_quot_bb);
    llvm::Value* l_primal_q = extractAsDouble(dividend);
    llvm::Value* r_primal_q = extractAsDouble(divisor);
    // Truncated division: trunc(l/r)
    llvm::Value* q_div = ctx_.builder().CreateFDiv(l_primal_q, r_primal_q);
    llvm::FunctionType* trunc_fty_q = llvm::FunctionType::get(
        ctx_.doubleType(), {ctx_.doubleType()}, false);
    llvm::FunctionCallee trunc_q = ctx_.module().getOrInsertFunction("trunc", trunc_fty_q);
    llvm::Value* q_primal = ctx_.builder().CreateCall(trunc_q, {q_div}, "quot_dual_primal");
    // Tangent = 0 (truncation kills the derivative).
    llvm::Value* q_zero_tangent = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* q_dual = llvm::ConstantAggregateZero::get(ctx_.dualNumberType()) /* ESH-0117: zero-fills fields 4-7 (ep-deriv jet) */;
    q_dual = ctx_.builder().CreateInsertValue(q_dual, q_primal, {0});
    q_dual = ctx_.builder().CreateInsertValue(q_dual, q_zero_tangent, {1});
    // 2nd-order dual: zero the e2 / e1e2 slots (avoid poison).
    q_dual = ctx_.builder().CreateInsertValue(q_dual, q_zero_tangent, {2});
    q_dual = ctx_.builder().CreateInsertValue(q_dual, q_zero_tangent, {3});
    llvm::Value* q_dual_tagged = autodiff_.packDualToTagged(q_dual);
    llvm::BasicBlock* dual_quot_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(outer_quot_merge);

    ctx_.builder().SetInsertPoint(normal_quot_bb);

    // Check operand types
    llvm::Value* dividend_is_int = ctx_.builder().CreateICmpEQ(dividend_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* divisor_is_int = ctx_.builder().CreateICmpEQ(divisor_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_INT64));
    llvm::Value* both_int = ctx_.builder().CreateAnd(dividend_is_int, divisor_is_int);

    llvm::BasicBlock* i128_path = llvm::BasicBlock::Create(ctx_.context(), "quot_i128", func);
    llvm::BasicBlock* check_i128_path = llvm::BasicBlock::Create(ctx_.context(), "quot_check_i128", func);
    llvm::BasicBlock* bn_path = llvm::BasicBlock::Create(ctx_.context(), "quot_bn", func);
    llvm::BasicBlock* scalar_path = llvm::BasicBlock::Create(ctx_.context(), "quot_scalar", func);
    llvm::BasicBlock* int_path = llvm::BasicBlock::Create(ctx_.context(), "quot_int", func);
    llvm::BasicBlock* double_path = llvm::BasicBlock::Create(ctx_.context(), "quot_double", func);
    llvm::BasicBlock* merge = llvm::BasicBlock::Create(ctx_.context(), "quot_merge", func);

    llvm::Value* any_i128 = emitIsI128Check(dividend, divisor);
    ctx_.builder().CreateCondBr(any_i128, i128_path, check_i128_path);

    ctx_.builder().SetInsertPoint(i128_path);
    llvm::Value* i128_quot_tagged = emitI128BinaryCall(dividend, divisor, 3);
    llvm::BasicBlock* i128_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(merge);

    ctx_.builder().SetInsertPoint(check_i128_path);
    llvm::Value* any_bignum = emitIsBignumCheck(dividend, divisor);
    ctx_.builder().CreateCondBr(any_bignum, bn_path, scalar_path);

    ctx_.builder().SetInsertPoint(bn_path);
    llvm::Value* bn_quot_tagged = emitBignumBinaryCall(dividend, divisor, 5);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* bn_exit = ctx_.builder().GetInsertBlock();

    // Scalar path: existing int64/double dispatch
    ctx_.builder().SetInsertPoint(scalar_path);
    ctx_.builder().CreateCondBr(both_int, int_path, double_path);

    // Integer path: use sdiv (truncates toward zero)
    ctx_.builder().SetInsertPoint(int_path);
    llvm::Value* a_int = tagged_.unpackInt64(dividend);
    llvm::Value* b_int = tagged_.unpackInt64(divisor);

    // Check for division by zero in integer path
    llvm::Value* int_is_zero = ctx_.builder().CreateICmpEQ(b_int,
        llvm::ConstantInt::get(ctx_.int64Type(), 0), "quot_zero_check");

    llvm::BasicBlock* int_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_int_zero", func);
    llvm::BasicBlock* int_overflow_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_int_overflow", func);
    llvm::BasicBlock* int_checked_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_int_checked", func);
    llvm::BasicBlock* int_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_int_safe", func);

    ctx_.builder().CreateCondBr(int_is_zero, int_zero_bb, int_checked_bb);

    // Division by zero path - raise exception
    ctx_.builder().SetInsertPoint(int_zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();

    // Safe integer division
    ctx_.builder().SetInsertPoint(int_checked_bb);
    /* The mathematical result of INT64_MIN / -1 is 2^63. It does not fit in
     * the tagged int64 representation, so use the exact bignum kernel rather
     * than LLVM SDiv's poison/overflow case or a rounded double. */
    llvm::Value* q_is_min = ctx_.builder().CreateICmpEQ(a_int,
        llvm::ConstantInt::get(ctx_.int64Type(), INT64_MIN));
    llvm::Value* q_is_neg1 = ctx_.builder().CreateICmpEQ(b_int,
        llvm::ConstantInt::get(ctx_.int64Type(), -1));
    llvm::Value* q_overflow = ctx_.builder().CreateAnd(q_is_min, q_is_neg1);
    ctx_.builder().CreateCondBr(q_overflow, int_overflow_bb, int_safe_bb);

    ctx_.builder().SetInsertPoint(int_overflow_bb);
    llvm::Value* overflow_result = emitBignumBinaryCall(dividend, divisor, 5);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* overflow_exit = ctx_.builder().GetInsertBlock();

    ctx_.builder().SetInsertPoint(int_safe_bb);
    llvm::Value* int_result = ctx_.builder().CreateSDiv(a_int, b_int, "sdiv_result");
    llvm::Value* int_tagged = tagged_.packInt64(int_result, true);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* int_exit = ctx_.builder().GetInsertBlock();

    // Double path: divide and truncate, and STAY INEXACT.
    //
    // R7RS 6.2.1 exactness contagion: an inexact operand makes the result
    // inexact, so `(quotient 7.0 2.0)` is 3.0, not the exact 3 — the same rule
    // that governs `modulo` / `remainder` above, and the same rule the bignum
    // runtime already follows for mixed operands. This path used to
    // `FPToSI` the truncated quotient into an int64 and pack it EXACT, which
    // broke that contract and, worse, silently fabricated values: because
    // FPToSI outside [INT64_MIN, INT64_MAX] is undefined behavior, the range
    // was clamped to +-2^63, so `(quotient 1e20 3.0)` — true value
    // 3.3333333333333332e19 — came back as the saturated exact integer
    // 9223372036854774784, and `(quotient 5.0 0.0)` returned that same
    // constant instead of raising, since trunc(+inf.0) clamps there too.
    //
    // Keeping the value as a double removes BOTH failure modes at the root:
    // there is no int64 conversion left to overflow, so no clamp is needed and
    // no UB is reachable, and the divisor test below is the only zero handling
    // required.
    ctx_.builder().SetInsertPoint(double_path);
    llvm::Value* a_dbl = extractAsDouble(dividend);
    llvm::Value* b_dbl = extractAsDouble(divisor);

    // R7RS 6.2.6: "it is an error if n2 is zero" — raise, exactly as the int64
    // path above does and as `modulo` does on both paths. Returning
    // trunc(+inf.0) would hand the caller a number, and a number is precisely
    // what a caller cannot detect as a failure.
    llvm::BasicBlock* dbl_zero_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_dbl_zero", func);
    llvm::BasicBlock* dbl_safe_bb = llvm::BasicBlock::Create(ctx_.context(), "quot_dbl_safe", func);
    ctx_.builder().CreateCondBr(
        ctx_.builder().CreateFCmpOEQ(b_dbl, llvm::ConstantFP::get(ctx_.doubleType(), 0.0),
                                     "quot_dbl_zero_check"),
        dbl_zero_bb, dbl_safe_bb);
    ctx_.builder().SetInsertPoint(dbl_zero_bb);
    raiseDivideByZeroException();
    ctx_.builder().CreateUnreachable();

    ctx_.builder().SetInsertPoint(dbl_safe_bb);
    llvm::Value* div_result = ctx_.builder().CreateFDiv(a_dbl, b_dbl, "fdiv_result");

    llvm::Function* trunc_func = eshkol::libm_codegen::unary(
        ctx_.module(), "trunc", ctx_.doubleType());

    llvm::Value* truncated = ctx_.builder().CreateCall(trunc_func, {div_result}, "trunc_result");
    llvm::Value* dbl_tagged = tagged_.packDouble(truncated);
    ctx_.builder().CreateBr(merge);
    llvm::BasicBlock* dbl_exit = ctx_.builder().GetInsertBlock();

    // Merge (bn / int / double).
    ctx_.builder().SetInsertPoint(merge);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 5, "quotient_result");
    phi->addIncoming(i128_quot_tagged, i128_exit);
    phi->addIncoming(bn_quot_tagged, bn_exit);
    phi->addIncoming(overflow_result, overflow_exit);
    phi->addIncoming(int_tagged, int_exit);
    phi->addIncoming(dbl_tagged, dbl_exit);
    llvm::BasicBlock* normal_quot_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(outer_quot_merge);

    // Outer merge (dual vs normal).
    ctx_.builder().SetInsertPoint(outer_quot_merge);
    llvm::PHINode* outer_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "quotient_outer");
    outer_phi->addIncoming(q_dual_tagged, dual_quot_exit);
    outer_phi->addIncoming(phi, normal_quot_exit);
    return outer_phi;
}

// === Unary Math Functions ===

/**
 * @brief Emits a call to a unary libm math function (e.g. sin, cos, sqrt, exp).
 *
 * Extracts the operand as a double (via extractAsDouble, so any numeric
 * tagged type is accepted), declares the named external function on demand
 * with signature `double(double)`, calls it, and packs the double result.
 *
 * @param operand Tagged operand.
 * @param func_name Name of the libm function to call (e.g. "sin").
 * @return Tagged double result of the math function.
 */
llvm::Value* ArithmeticCodegen::mathFunc(llvm::Value* operand, const std::string& func_name) {
    if (!operand) {
        return tagged_.packDouble(llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    }

    // Extract operand as double
    llvm::Value* val = extractAsDouble(operand);

    // Get or declare the math function
    llvm::Function* math_fn = ctx_.module().getFunction(func_name);
    if (!math_fn) {
        llvm::FunctionType* fn_type = llvm::FunctionType::get(
            ctx_.doubleType(),
            {ctx_.doubleType()},
            false);
        math_fn = llvm::Function::Create(fn_type, llvm::Function::ExternalLinkage,
                                         func_name, &ctx_.module());
    }

    llvm::Value* result = ctx_.builder().CreateCall(math_fn, {val}, func_name + "_result");
    return tagged_.packDouble(result);
}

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
