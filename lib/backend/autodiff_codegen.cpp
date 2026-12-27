/*
 * Copyright (C) tsotchke
 *
 * SPDX-License-Identifier: MIT
 *
 * AutodiffCodegen implementation
 *
 * Note: The complex autodiff implementations remain in llvm_codegen.cpp
 * for now due to extensive dependencies on AST codegen, tape management,
 * and runtime library functions. This module provides the interface.
 */

#include <eshkol/core/ast_routing.h>
#include <cmath>
#include <limits>
#include <eshkol/backend/autodiff_codegen.h>
#include <eshkol/backend/llvm_compat.h>
#include <eshkol/backend/libm_codegen.h>
#include <eshkol/backend/binding_codegen.h>
#include <eshkol/backend/closure_capture_scope.h>

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

#include <eshkol/logger.h>
#include <eshkol/runtime_exports.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Intrinsics.h>
#include <llvm/Config/llvm-config.h>
#include <array>
#include <unordered_set>
#include <unordered_map>
#include <vector>
#include <set>
#include <string>
#include <cstring>
#include <cstdlib>
#include <cctype>

// LLVM VERSION COMPATIBILITY
#if LLVM_VERSION_MAJOR >= 21
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getDeclaration(mod, id, types)
#endif

namespace eshkol {

// loadClosureArity exported inside namespace eshkol
// A closure's declared argument count: two bytes wide
// (ESHKOL_CLOSURE_ARITY), read from the object the tagged value points at.
llvm::Value* loadClosureArity(eshkol::CodegenContext& ctx, llvm::Value* closure_ptr) {
    auto& b = ctx.builder();
    auto byte_at = [&](size_t offset) {
        return b.CreateZExt(
            b.CreateLoad(ctx.int8Type(),
                         b.CreateGEP(ctx.int8Type(), closure_ptr,
                                     llvm::ConstantInt::get(ctx.int64Type(), offset))),
            ctx.int64Type());
    };
    return b.CreateOr(byte_at(offsetof(eshkol_closure_t, input_arity)),
                      b.CreateShl(byte_at(offsetof(eshkol_closure_t, input_arity_high)),
                                  llvm::ConstantInt::get(ctx.int64Type(), 8)));
}


uint64_t adResolveValueArity(llvm::Function* func_ptr, uint64_t table_arity);

bool denseTensorADNodesEnabled() {
    static const bool enabled = [] {
        const char* raw = std::getenv("ESHKOL_DENSE_TENSOR_AD_NODES");
        if (!raw) return true;                 /* dense is the shipped path */
        std::string v(raw);
        for (char& c : v) c = (char)std::tolower((unsigned char)c);
        return !(v == "0" || v == "off" || v == "false" || v == "no");
    }();
    return enabled;
}

AutodiffCodegen::AutodiffCodegen(CodegenContext& ctx, TaggedValueCodegen& tagged, MemoryCodegen& mem)
    : ctx_(ctx)
    , tagged_(tagged)
    , mem_(mem) {
    eshkol_debug("AutodiffCodegen initialized");
}

// ===== DUAL NUMBER OPERATIONS (Forward-mode AD) =====
// Fully implemented - these are self-contained and don't depend on AST codegen
//
// SECOND-ORDER / NESTED forward-mode AD.
// ----------------------------------------------------------------------
// A dual number is a 4-component truncated bivariate Taylor jet
//     v = f0 + f1*e1 + f2*e2 + f3*e1*e2      (e1^2 = e2^2 = 0)
// stored as the LLVM struct {primal, d1, d2, d12}.  Each `derivative`
// nesting level (and each of the two arguments a Hessian differentiates
// w.r.t.) is tagged with a distinct perturbation e1 or e2 — this is the
// standard cure for "perturbation confusion".  Single-level AD only ever
// touches f0/f1, so the representation is backward-compatible: a plain
// {primal, tangent} dual is just {primal, tangent, 0, 0}.
//
// Arithmetic on these jets is exact and finite (no recursion, no finite
// differences); the closed forms are implemented below.

// ============================================================================
// ESH-0188 (P3): subsuming the transitional 8-component jet into the tower.
// ----------------------------------------------------------------------
// PR #138 (ESH-0117) added a THIRD independent nilpotent perturbation `ep`
// (reverse-seed) alongside the existing e1/e2 forward levels so that
// `gradient` could see through a 2-level-deep nested `derivative` chain: that
// is a genuine 3-way SIMULTANEOUS mixed partial (inner forward variable,
// outer forward variable, reverse-seed direction), i.e. exactly
// {1,e1,e2,ep,e1e2,e1ep,e2ep,e1e2ep} — the "hyper-dual" basis the design doc
// (docs/design/AD_TAYLOR_TOWER.md §3) calls the 2^3 wall.
//
// P1/P2 (ESH-0186/0187) built an arbitrary-order UNIVARIATE Taylor tower with
// an explicit epoch-tag confusion model (lib/core/runtime_taylor.c) and
// already subsume the part of the jet's job that IS univariate: a pure chain
// of nested `derivative` calls threading one variable (no independent second
// or third direction) is detected by detectPureDerivChain() below and routed
// through that tower for depth >= 3, unchanged by this phase.
//
// What that univariate tower cannot express is the *simultaneous* multi-
// directional case: `gradient` over `p` wrapping `derivative` over `x`
// wrapping `derivative` over `xx`, where `p`, `x` and `xx` are three
// independent perturbation directions and the quantity of interest is their
// full mixed partial. A single-direction power series has no way to hold
// three orthogonal directions; representing them exactly requires either (a)
// genuine multivariate directional propagation (Griewank-Utke-Walther,
// design doc §7 — Phase P4, ESH-0189) or (b) tower-valued reverse-tape
// primals/adjoints (design doc §8 — Phase P5, ESH-0190). Both are later,
// independently-gated phases owned by their own work — building either one
// early, inside P3, would be exactly the kind of undocumented scope-creep
// the phase boundaries exist to prevent.
//
// P3's scope is therefore: (1) retire the dead compile-time-depth
// predecessor of this mechanism (seedDerivativeInput/extractDerivativeResult,
// superseded by the ESH-0070 runtime-level mechanism and unreferenced —
// removed above), (2) express the jet's THREE perturbation slots through
// named epoch-style constants instead of magic field indices so the
// confusion-avoidance discipline reads the same way here as it does in the
// tower's EPOCH_TAG model (inc/eshkol/eshkol.h), and (3) keep the remaining
// 8-field arithmetic as a clearly-delimited, BOUNDED thin adapter: it never
// grows past 3 simultaneous directions (unlike a hypothetical N-level nested
// jet, which is the actual "2^N wall" the tower design eliminates), it is
// gated behind detectPureDerivChain's depth<3 fallthrough plus a live reverse
// tape, and JET4 (order <= 2, no reverse tape live) is untouched — the ep
// fields stay compile-time-constant zero and fold away. Full removal is
// blocked on P4/P5 landing; see docs/design/AD_TAYLOR_TOWER.md §12.
// ============================================================================

namespace {

// Named perturbation slots for the top-level jet fields (used when SEEDING a
// fresh perturbation — see seedForwardAndPush / maybeJetLiftTapeOperand).
// These are the epoch-style tags of the note above: kJetE1/kJetE2 are the two
// forward nesting levels, kJetEp is the reverse-seed companion direction.
enum DualJetSlot : unsigned {
    kJetE1 = 1,  // innermost live forward `derivative` level
    kJetE2 = 2,  // next forward nesting level out
    kJetEp = 4,  // reverse-seed companion (ESH-0117/ESH-0188), field 4 = dvalue/dep primal
};

// ESH-0221: true if `v` is a named-let / TCO loop-variable alloca (named
// "<name>_tco"). codegenLambda captures such allocas BY VALUE (its
// is_let_alloca gate excludes the "_tco" suffix — see llvm_codegen.cpp
// codegenLambda's free-variable capture loop) — the lambda's own body then
// reads its capture parameter with a SINGLE load, expecting a value-typed
// slot, not a pointer-marker to re-dereference.
//
// The manual free-variable-capture RECONSTRUCTION below (derivative,
// gradient, and the shared jacobian/hessian/divergence/curl/laplacian
// capture resolvers) independently looks up a captured variable's `storage`
// Value* via symbol_table_/global_symbol_table_ and decides how to forward
// it to the differentiated function using a single test:
// `storage->getType()->isPointerTy()`. A TCO loop-carried parameter's
// alloca IS pointer-typed (every AllocaInst is), so — absent this check —
// it fell into the "mutable/let-bound variable" branch that packs the
// alloca's ADDRESS as an int64-tagged pointer-marker for the callee to
// re-dereference (double indirection). But the callee lambda, for a _tco
// free variable, does a SINGLE load expecting the actual value — so it
// read the raw alloca address bit-pattern as if it were the captured
// double, producing garbage (a stack address reinterpreted as ~1e9-1e10)
// for scalars, and corrupted-list/segfault symptoms for captured pairs.
//
// This mirrors map_codegen.cpp's isTcoLoopAlloca (bug-RR) — same
// value-vs-pointer capture-convention mismatch, different codegen path.
/**
 * @brief True if `v` is a named-let/TCO loop-variable alloca (name ends in "_tco").
 *
 * Distinguishes a TCO loop-carried parameter's alloca — which codegenLambda
 * captures BY VALUE — from an ordinary mutable-variable alloca, whose address
 * would otherwise be packed as a pointer-marker and misread as a raw double
 * by the callee's single-load capture convention (mirrors map_codegen.cpp's
 * isTcoLoopAlloca, bug-RR).
 *
 * @param v candidate captured storage value.
 * @return true iff `v` is an AllocaInst whose name ends with "_tco".
 */
bool isTcoLoopAlloca(llvm::Value* v) {
    auto* a = llvm::dyn_cast_or_null<llvm::AllocaInst>(v);
    if (!a) return false;
    llvm::StringRef name = a->getName();
    return name.size() >= 4 && name.substr(name.size() - 4) == "_tco";
}

// Read component `idx` of a dual struct value.
// 0=primal,1=e1,2=e2,3=e1e2 (value 4-jet); 4..7 = the ep-derivative 4-jet
// (ESH-0117: d(value 4-jet)/dep, ep = reverse-seed infinitesimal).
inline llvm::Value* dualField(CodegenContext& ctx, llvm::Value* dual, unsigned idx) {
    return ctx.builder().CreateExtractValue(dual, {idx});
}

// Build a dual from all EIGHT components (value 4-jet v0..v3, ep-deriv 4-jet
// p0..p3). This is the canonical constructor for the ESH-0117 mixed-mode jet.
inline llvm::Value* makeDual8(CodegenContext& ctx,
                              llvm::Value* v0, llvm::Value* v1,
                              llvm::Value* v2, llvm::Value* v3,
                              llvm::Value* p0, llvm::Value* p1,
                              llvm::Value* p2, llvm::Value* p3) {
    llvm::Value* d = llvm::UndefValue::get(ctx.dualNumberType());
    auto& b = ctx.builder();
    d = b.CreateInsertValue(d, v0, {0});
    d = b.CreateInsertValue(d, v1, {1});
    d = b.CreateInsertValue(d, v2, {2});
    d = b.CreateInsertValue(d, v3, {3});
    d = b.CreateInsertValue(d, p0, {4});
    d = b.CreateInsertValue(d, p1, {5});
    d = b.CreateInsertValue(d, p2, {6});
    d = b.CreateInsertValue(d, p3, {7});
    return d;
}

// Build a dual from the value 4-jet only; the ep-derivative 4-jet defaults to
// zero. Used by every non-mixed-mode construction site — bit-compatible with
// the historical 4-field dual (fields 4-7 are simply 0).
inline llvm::Value* makeDual4(CodegenContext& ctx,
                              llvm::Value* f0, llvm::Value* f1,
                              llvm::Value* f2, llvm::Value* f3) {
    llvm::Value* zero = llvm::ConstantFP::get(ctx.doubleType(), 0.0);
    return makeDual8(ctx, f0, f1, f2, f3, zero, zero, zero, zero);
}

// SW-222: a product in which `a` is a perturbation coefficient (a
// non-primal jet component): an exactly zero `a` is structurally absent and
// contributes nothing, even against an infinite factor. IEEE 0 * inf = NaN
// would otherwise poison every component of a carrier that meets a pole, and
// d/dx (1/x) at 0 came back NaN instead of the closed form's -inf. A zero
// PRIMAL is a value and keeps IEEE semantics, so the derivative of x * (1/x)
// at 0 stays NaN. `b_pert` marks `b` as a perturbation coefficient too. The
// runtime kernel applies the same rule (zfma in runtime_taylor.c).
inline llvm::Value* pertMul(CodegenContext& ctx, llvm::Value* a, bool a_pert,
                            llvm::Value* b, bool b_pert) {
    auto& bld = ctx.builder();
    llvm::Value* zero = llvm::ConstantFP::get(ctx.doubleType(), 0.0);
    llvm::Value* product = bld.CreateFMul(a, b);
    if (!a_pert && !b_pert) return product;
    llvm::Value* absent = nullptr;
    if (a_pert) absent = bld.CreateFCmpOEQ(a, zero);
    if (b_pert) {
        llvm::Value* bz = bld.CreateFCmpOEQ(b, zero);
        absent = absent ? bld.CreateOr(absent, bz) : bz;
    }
    return bld.CreateSelect(absent, zero, product);
}

// Bilinear product of two 4-jets {j0,j1,j2,j3} (monomials 1,e1,e2,e1e2),
// keeping the mixed e1e2 cross term. Shared by dualMul and the ep-derivative
// propagation of dualUnaryChain. Components 1..3 are perturbation
// coefficients; component 0 is one too when its jet is an ep-derivative jet
// (`a0_pert`, `b0_pert`), and a primal otherwise.
inline std::array<llvm::Value*, 4> jet4Mul(CodegenContext& ctx,
        llvm::Value* a0, llvm::Value* a1, llvm::Value* a2, llvm::Value* a3,
        llvm::Value* b0, llvm::Value* b1, llvm::Value* b2, llvm::Value* b3,
        bool a0_pert, bool b0_pert) {
    auto& b = ctx.builder();
    auto m = [&](llvm::Value* x, bool xp, llvm::Value* y, bool yp) {
        return pertMul(ctx, x, xp, y, yp);
    };
    llvm::Value* r0 = m(a0, a0_pert, b0, b0_pert);
    llvm::Value* r1 = b.CreateFAdd(m(a1, true, b0, b0_pert), m(a0, a0_pert, b1, true));
    llvm::Value* r2 = b.CreateFAdd(m(a2, true, b0, b0_pert), m(a0, a0_pert, b2, true));
    llvm::Value* r3 = b.CreateFAdd(
        b.CreateFAdd(m(a3, true, b0, b0_pert), m(a1, true, b2, true)),
        b.CreateFAdd(m(a2, true, b1, true), m(a0, a0_pert, b3, true)));
    return {r0, r1, r2, r3};
}

// Apply a scalar unary function g to a dual, propagating BOTH forward
// perturbation slots and the mixed second-order term exactly:
//   g(u) = g(a) + g'(a)(d1 e1 + d2 e2 + d12 e1e2)
//                + g''(a)(d1 d2) e1e2      (the only surviving 2nd-order term)
// where fa=g(a), fpa=g'(a), fppa=g''(a) at the primal a = field 0.
//
// ESH-0117: the ep-derivative 4-jet (fields 4-7) propagates by the chain rule
// as g'(F) ⊗ Fp, where g'(F) is the value 4-jet of the FUNCTION g' evaluated
// at F (needing g'''=fpppa for its e1e2 component) and Fp is the incoming
// ep-derivative 4-jet. fpppa may be null when the 3rd derivative is not
// supplied; then the g''' contribution to the triple (e1 e2 ep) term is
// dropped — exact whenever ep does not flow through this function's argument
// (the common case, since a captured reverse variable enters as a
// multiplicative/additive factor around the shape, not inside a transcendental
// of the forward variable).
inline llvm::Value* dualUnaryChain(CodegenContext& ctx, llvm::Value* dual,
                                   llvm::Value* fa, llvm::Value* fpa, llvm::Value* fppa,
                                   llvm::Value* fpppa = nullptr) {
    auto& b = ctx.builder();
    llvm::Value* d1 = b.CreateExtractValue(dual, {1});
    llvm::Value* d2 = b.CreateExtractValue(dual, {2});
    llvm::Value* d12 = b.CreateExtractValue(dual, {3});
    // IEEE products throughout: g^(k)(a) is a precomputed number, and an
    // infinite one times a zero coefficient is genuinely indeterminate here
    // (a pole of higher order than the seed), so it must stay NaN. Poles are
    // introduced soundly only by the division recurrence (dualDiv, SW-222).
    auto m = [&](llvm::Value* x, llvm::Value* y) { return b.CreateFMul(x, y); };
    llvm::Value* d1d2 = m(d1, d2);
    // value 4-jet: chain with (g, g', g'')
    llvm::Value* o1 = m(fpa, d1);
    llvm::Value* o2 = m(fpa, d2);
    llvm::Value* o3 = b.CreateFAdd(m(fpa, d12), m(fppa, d1d2));
    // g'(F) 4-jet: chain with (g', g'', g''')
    if (!fpppa) fpppa = llvm::ConstantFP::get(ctx.doubleType(), 0.0);
    llvm::Value* g0 = fpa;
    llvm::Value* g1 = m(fppa, d1);
    llvm::Value* g2 = m(fppa, d2);
    llvm::Value* g3 = b.CreateFAdd(m(fppa, d12), m(fpppa, d1d2));
    // ep-derivative: g'(F) ⊗ Fp  (Fp = incoming fields 4-7)
    llvm::Value* p0 = b.CreateExtractValue(dual, {4});
    llvm::Value* p1 = b.CreateExtractValue(dual, {5});
    llvm::Value* p2 = b.CreateExtractValue(dual, {6});
    llvm::Value* p3 = b.CreateExtractValue(dual, {7});
    std::array<llvm::Value*, 4> pr = jet4Mul(ctx, g0, g1, g2, g3, p0, p1, p2, p3,
                                             /*a0_pert=*/false, /*b0_pert=*/true);
    return makeDual8(ctx, fa, o1, o2, o3, pr[0], pr[1], pr[2], pr[3]);
}

} // anonymous namespace

// ESH-0070: perturbation-level tagging is now a RUNTIME counter
// (ctx_.adPertLevel()), pushed/popped around each forward-mode call — see
// seedForwardAndPush / popAndExtractForward. The previous compile-time
// file-static depth could not see across a function-call / named-let TCO
// boundary, so a gradient/derivative reached through a called function
// clobbered the outer perturbation. Slot: level 0 -> e1, level 1 -> e2.

/**
 * @brief Seed a fresh single-level forward-mode dual number {primal, tangent}.
 *
 * Builds the 8-field jet with only field 0 (primal) and field 1 (e1 tangent)
 * populated; all other slots (e2, e1e2, and the full ep-derivative 4-jet) are
 * explicitly zeroed so second derivatives and reverse-seed dependence start
 * from a known-zero state rather than uninitialised memory.
 *
 * @param primal function value at the seed point.
 * @param tangent seed derivative (usually 1.0).
 * @return the constructed dual-number LLVM struct value, or nullptr if either input is null.
 */
llvm::Value* AutodiffCodegen::createDualNumber(llvm::Value* primal, llvm::Value* tangent) {
    if (!primal || !tangent) return nullptr;
    // {primal, tangent(e1), 0(e2), 0(e1e2)} — single-level seed.  The e2/e1e2
    // slots MUST be explicitly zeroed (a 4-field alloca would leave them
    // uninitialised → garbage second derivatives).
    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    return makeDual4(ctx_, primal, tangent, zero, zero);
}

// ESH-0188 (P3): the compile-time-`int depth` seed/extract pair that used to
// live here (seedDerivativeInput/extractDerivativeResult) was the pre-ESH-0070
// perturbation-tagging mechanism — see the header for why it was removed.

// ===== ESH-0070: runtime-level forward-mode perturbation tagging =====
// The perturbation level is a runtime counter (ctx_.adPertLevel()), pushed and
// popped around each forward-mode derivative/gradient CALL. This is what makes
// nesting across a function-call / named-let TCO boundary correct: the inner
// derivative reads the level the OUTER one left live and therefore seeds a
// distinct perturbation slot (e2) instead of clobbering the outer's (e1).
// Compile-time lexical depth could not see across the call boundary; a runtime
// push/pop around the call is, by construction, invariant under TCO re-entry.

/** @brief Load the runtime forward-mode perturbation-level counter (`__ad_pert_level`), or 0 if the global is absent. */
llvm::Value* AutodiffCodegen::adPertLevelLoad() {
    llvm::GlobalVariable* g = ctx_.adPertLevel();
    if (!g) return llvm::ConstantInt::get(ctx_.int64Type(), 0);
    return ctx_.builder().CreateLoad(ctx_.int64Type(), g, "pert_level");
}

/** @brief Store a new value into the runtime forward-mode perturbation-level counter global. */
void AutodiffCodegen::adPertLevelStore(llvm::Value* level) {
    llvm::GlobalVariable* g = ctx_.adPertLevel();
    if (!g) return;
    ctx_.builder().CreateStore(level, g);
}

// ESH-0190 (P5): enter a Taylor-tower differentiation context. Increments the
// active-depth counter and records the current tower order, so that reverse-tape
// AD nodes reaching arithmetic inside the tower body (the lambda, compiled
// separately) are frozen to dual-towers rather than swallowed by the tape.
/**
 * @brief Enter a Taylor-tower differentiation context (ESH-0190/P5).
 *
 * Increments the active-tower-depth counter and records the current tower
 * order, so reverse-tape AD nodes reaching arithmetic inside the tower body
 * are frozen to dual-towers (via towerLiftOperand) instead of being recorded
 * on the tape.
 *
 * @param order_i32 the tower order (as i32) to record as the active order.
 */
void AutodiffCodegen::towerCtxPush(llvm::Value* order_i32) {
    auto& b = ctx_.builder();
    llvm::GlobalVariable* ga = ctx_.adTowerActive();
    llvm::GlobalVariable* go = ctx_.adTowerOrder();
    if (ga) {
        llvm::Value* d = b.CreateLoad(ctx_.int64Type(), ga, "twr_depth");
        b.CreateStore(b.CreateAdd(d, llvm::ConstantInt::get(ctx_.int64Type(), 1)), ga);
    }
    if (go && order_i32) {
        llvm::Value* o64 = b.CreateIntCast(order_i32, ctx_.int64Type(), true);
        b.CreateStore(o64, go);
    }
}

// ESH-0190 (P5): leave a Taylor-tower differentiation context (decrement depth).
// The order global is left as-is: a foreign-tag constant tower zero-extends, so
// a stale innermost order is harmless while depth > 0, and unread at depth 0.
/**
 * @brief Leave a Taylor-tower differentiation context, decrementing the active-depth counter.
 *
 * Clamps the depth at 0 defensively; the order global is left stale (harmless
 * while depth > 0, unread at depth 0).
 */
void AutodiffCodegen::towerCtxPop() {
    auto& b = ctx_.builder();
    llvm::GlobalVariable* ga = ctx_.adTowerActive();
    if (!ga) return;
    llvm::Value* d = b.CreateLoad(ctx_.int64Type(), ga, "twr_depth");
    llvm::Value* dm = b.CreateSub(d, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    // clamp at 0 (defensive; balanced push/pop keeps it >= 0)
    llvm::Value* neg = b.CreateICmpSLT(dm, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    dm = b.CreateSelect(neg, llvm::ConstantInt::get(ctx_.int64Type(), 0), dm);
    b.CreateStore(dm, ga);
}

// === ESH-0186: runtime Taylor-tower kernel declarations (lib/core/runtime_taylor.c) ===
namespace {
/** @brief Get or declare `eshkol_taylor_seed_tagged` (arena*, point tagged*, order i32, out tagged*) -> void, the runtime Taylor-tower seeding kernel. */
llvm::Function* getTaylorSeedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_seed_tagged")) return f;
    // void eshkol_taylor_seed_tagged(arena*, const tagged* point, i32 order, tagged* out)
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p, p, ctx.int32Type(), p}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_seed_tagged", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_extract` (tower tagged*, n i32) -> double, extracting a bare k-th derivative as a double from a Taylor tower. */
llvm::Function* getTaylorExtractFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract")) return f;
    // double eshkol_taylor_extract(const tagged* tower, i32 n)
    // ESH-0190 (P5): the plain double extraction, still used by the
    // reverse-over-Taylor tangent path (which needs f^(k) as a bare double to
    // record the local linearization / build the outer jet). The exactness-
    // preserving eshkol_taylor_extract_tagged (P6) is used for the plain,
    // no-tangent return.
    auto* ft = llvm::FunctionType::get(ctx.doubleType(),
        {ctx.ptrType(), ctx.int32Type()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_extract", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_extract_tagged` (arena*, tower tagged*, n i32, out tagged*) -> void; exactness-preserving extraction (ESH-0191/P6) that returns f^(n) as an exact tagged value instead of forcing a double. */
llvm::Function* getTaylorExtractTaggedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract_tagged")) return f;
    // void eshkol_taylor_extract_tagged(arena*, const tagged* tower, i32 n, tagged* out)
    // ESH-0191 (P6): tagged out-param (not a raw double) so an exact tower's
    // f^(n) = n!*c[n] comes back as an exact int64/bignum/rational tagged
    // value instead of being force-cast to double.
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p /*arena*/, p /*tower*/, ctx.int32Type(), p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_extract_tagged", &ctx.module());
}
// ESH-0190 (P5): reverse-over-Taylor extraction / lift helpers.
/** @brief Get or declare `eshkol_taylor_has_tangent` (tower tagged*) -> i32, testing whether a Taylor tower carries a reverse-seed tangent (ESH-0190/P5). */
llvm::Function* getTaylorHasTangentFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_has_tangent")) return f;
    // i32 eshkol_taylor_has_tangent(const tagged* tower)
    auto* ft = llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_has_tangent", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_extract_tangent` (tower tagged*, n i32) -> double, extracting the seed-tangent of the k-th coefficient (ESH-0190/P5 reverse-over-Taylor). */
llvm::Function* getTaylorExtractTangentFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract_tangent")) return f;
    // double eshkol_taylor_extract_tangent(const tagged* tower, i32 n)
    auto* ft = llvm::FunctionType::get(ctx.doubleType(),
        {ctx.ptrType(), ctx.int32Type()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_extract_tangent", &ctx.module());
}

/** @brief Exact/tagged counterpart of eshkol_taylor_extract_tangent(). */
llvm::Function* getTaylorExtractTangentTaggedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract_tangent_tagged")) return f;
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                   "eshkol_taylor_extract_tangent_tagged", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_lift_ad_node` (arena*, node void*, order i32, out tagged*) -> void, lifting a reverse-tape AD node into a dual-tower constant. */
llvm::Function* getTaylorLiftAdNodeFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_lift_ad_node")) return f;
    // void eshkol_taylor_lift_ad_node(arena*, void* node, i32 order, tagged* out)
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p, p, ctx.int32Type(), p}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_lift_ad_node", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_coeffs_list` (arena*, tower tagged*, k i32, tape*, out tagged*) -> void, extracting the first K+1 Taylor coefficients as a Scheme list without discarding an attached perturbation. */
llvm::Function* getTaylorCoeffsFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_coeffs_list")) return f;
    // void eshkol_taylor_coeffs_list(arena*, const tagged* tower, i32 k,
    //                                tape*, tagged* out)
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p /*arena*/, p /*tower*/, ctx.int32Type(), p /*tape*/, p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_coeffs_list", &ctx.module());
}
/** ADR-0057: arm (or, with a null tape, disarm) the forward-column retry of an outermost reverse pass; returns the previously armed tape. */
llvm::Value* emitRetryArm(CodegenContext& ctx, llvm::Value* tape_or_null) {
    llvm::FunctionCallee f = ctx.module().getOrInsertFunction("eshkol_ad_retry_arm",
        llvm::FunctionType::get(ctx.ptrType(), {ctx.ptrType()}, false));
    return ctx.builder().CreateCall(f, {tape_or_null});
}
/** @brief Get or declare `eshkol_ad_nested_seed` (arena*, point tagged*, order i32, level i64, tower_pass i32, tower_depth i64, out tagged*) -> i64 route (ADR-0027, ADR-0057). */
llvm::Function* getAdNestedSeedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_ad_nested_seed")) return f;
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.int64Type(),
        {p /*arena*/, p /*point*/, ctx.int32Type() /*order*/, ctx.int64Type() /*level*/,
         ctx.int32Type() /*tower_pass*/, ctx.int64Type() /*tower_depth*/, p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_ad_nested_seed", &ctx.module());
}
/** @brief Get or declare `eshkol_ad_nested_extract` (arena*, result tagged*, route i64, order i32, want_list i32, out tagged*) -> void (ADR-0027, ADR-0057). */
llvm::Function* getAdNestedExtractFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_ad_nested_extract")) return f;
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p /*arena*/, p /*result*/, ctx.int64Type() /*route*/, ctx.int32Type() /*order*/,
         ctx.int32Type() /*want_list*/, p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_ad_nested_extract", &ctx.module());
}
} // namespace

/**
 * @brief Seed a fresh forward-mode perturbation on `point_tagged` and push the runtime nesting level.
 *
 * In Taylor-tower mode (adTowerMode_ != NONE), seeds a heap tower of the
 * requested order via eshkol_taylor_seed_tagged and pushes the tower
 * differentiation context (towerCtxPush) instead of using the jet path.
 * Otherwise, increments the runtime perturbation-level counter and inserts a
 * unit tangent into the level-appropriate slot of the 8-jet (level 0 -> e1,
 * level 1 -> e2, level >= 2 -> ep), preserving any perturbation the incoming
 * point already carries so outer nesting survives.
 *
 * @param point_tagged the evaluation point as a tagged value (may already be a dual/tower).
 * @param out_level if non-null, receives the pre-push perturbation level (to restore later via popAndExtractForward).
 * @return the seeded point as a tagged dual number or tower, ready to pass into the differentiated closure.
 */
llvm::Value* AutodiffCodegen::seedForwardAndPush(llvm::Value* point_tagged,
                                               llvm::Value** out_level) {
    auto& b = ctx_.builder();
    auto* fn = b.GetInsertBlock()->getParent();
    llvm::Value* level = adPertLevelLoad();
    if (out_level) *out_level = level;
    llvm::IRBuilder<> entry(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    auto* result = entry.CreateAlloca(ctx_.taggedValueType(), nullptr, "complex_seed_result");
    auto* route = entry.CreateAlloca(ctx_.int64Type(), nullptr, "complex_seed_route");
    auto* complex_bb = llvm::BasicBlock::Create(ctx_.context(), "seed_complex", fn);
    auto* scalar_bb = llvm::BasicBlock::Create(ctx_.context(), "seed_scalar", fn);
    auto* done = llvm::BasicBlock::Create(ctx_.context(), "seed_join", fn);
    b.CreateCondBr(b.CreateICmpEQ(tagged_.getBaseType(tagged_.getType(point_tagged)),
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX)), complex_bb, scalar_bb);

    b.SetInsertPoint(complex_bb);
    ComplexCodegen complex(ctx_, tagged_, mem_);
    auto* real = complex.componentTagged(point_tagged, false);
    auto* imag = complex.componentTagged(point_tagged, true);
    // dz=1: seed only the real coordinate. The imaginary coordinate is a
    // constant for this pass, retaining any enclosing carrier it already has.
    auto* seeded_real = seedForwardAndPushPlain(real, nullptr);
    b.CreateStore(b.CreateLoad(ctx_.int64Type(), nestedRouteSlot_), route);
    auto* carrier = complex.packCarrierComplex(
        adPointToDouble(real, "complex derivative real coordinate"),
        adPointToDouble(imag, "complex derivative imaginary coordinate"), seeded_real, imag);
    b.CreateStore(carrier, result);
    b.CreateBr(done);

    b.SetInsertPoint(scalar_bb);
    auto* seeded_scalar = seedForwardAndPushPlain(point_tagged, nullptr);
    b.CreateStore(b.CreateLoad(ctx_.int64Type(), nestedRouteSlot_), route);
    b.CreateStore(seeded_scalar, result);
    b.CreateBr(done);
    b.SetInsertPoint(done);
    nestedRouteSlot_ = route;
    nestedRouteByLevel_[level] = route;
    return b.CreateLoad(ctx_.taggedValueType(), result);
}

llvm::Value* AutodiffCodegen::seedForwardAndPushPlain(llvm::Value* point_tagged,
                                                 llvm::Value** out_level) {
    auto& b = ctx_.builder();
    llvm::Value* level = adPertLevelLoad();
    if (out_level) *out_level = level;
    nestedRouteSlot_ = nullptr;

    // ── ESH-0402: nested-carrier probe (ledger SW-03/SW-04) ─────────────────
    // Both forward carriers used to collapse an incoming carrier to its scalar
    // value here, so every composition through `derivative-n`/`taylor` answered
    // a silent zero. eshkol_ad_nested_seed inspects the point at RUNTIME and
    // returns ESH_AD_NEST_NONE for anything that is not already an enclosing
    // pass's carrier — which is every non-nested pass, so the code below is
    // reached unchanged in the overwhelmingly common case. When it IS nested,
    // the runtime seeds the composed carrier (see the block comment above
    // eshkol_ad_nested_seed in lib/core/runtime_taylor.c) and the route is
    // recorded for the matching popAndExtractForward.
    if (!b.GetInsertBlock() || !b.GetInsertBlock()->getParent())
        return seedForwardAndPushCore(point_tagged, level);

    llvm::Function* nfn = b.GetInsertBlock()->getParent();
    llvm::AllocaInst* np_slot;
    llvm::AllocaInst* nout_slot;
    llvm::AllocaInst* nroute_slot;
    llvm::AllocaInst* nseed_slot;
    {
        llvm::IRBuilder<> eb(&nfn->getEntryBlock(), nfn->getEntryBlock().begin());
        np_slot     = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_point");
        nout_slot   = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_seed_out");
        nroute_slot = eb.CreateAlloca(ctx_.int64Type(), nullptr, "nest_route");
        nseed_slot  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_seeded");
    }
    b.CreateStore(point_tagged, np_slot);

    const bool tower_pass = (adTowerMode_ != TowerMode::NONE && adTowerOrder_);
    llvm::Value* nest_order = tower_pass
        ? adTowerOrder_ : llvm::ConstantInt::get(ctx_.int32Type(), 1);
    // ADR-0027: the runtime decides whether this pass runs as a LEVEL from the
    // forward level, the open tower/level depth and the point itself.
    llvm::Value* tower_depth = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    if (llvm::GlobalVariable* ga = ctx_.adTowerActive())
        tower_depth = b.CreateLoad(ctx_.int64Type(), ga, "nest_tower_depth");
    llvm::Value* route = b.CreateCall(getAdNestedSeedFunc(ctx_),
        {getArenaPtr(), np_slot, nest_order, level,
         llvm::ConstantInt::get(ctx_.int32Type(), tower_pass ? 1 : 0), tower_depth, nout_slot});
    b.CreateStore(route, nroute_slot);
    nestedRouteSlot_ = nroute_slot;

    llvm::BasicBlock* nest_bb  = llvm::BasicBlock::Create(ctx_.context(), "nest_seed", nfn);
    llvm::BasicBlock* plain_bb = llvm::BasicBlock::Create(ctx_.context(), "nest_plain", nfn);
    llvm::BasicBlock* seed_done = llvm::BasicBlock::Create(ctx_.context(), "nest_seed_done", nfn);
    b.CreateCondBr(b.CreateICmpNE(route, llvm::ConstantInt::get(ctx_.int64Type(), ESH_AD_NEST_NONE)),
                   nest_bb, plain_bb);

    // Nested: the runtime already seeded this pass's LEVEL. The tower context
    // is pushed for EVERY level pass, jet arm included, so a pass nested
    // inside this one sees a live level (ADR-0027 section 3). Balanced with
    // the pop in popAndExtractForwardPlain.
    b.SetInsertPoint(nest_bb);
    b.CreateStore(b.CreateLoad(ctx_.taggedValueType(), nout_slot), nseed_slot);
    towerCtxPush(tower_pass ? adTowerOrder_ : llvm::ConstantInt::get(ctx_.int32Type(), 1));
    b.CreateBr(seed_done);

    // Not nested: the pass seeds exactly as it always has.
    b.SetInsertPoint(plain_bb);
    llvm::Value* plain_seed = seedForwardAndPushCore(point_tagged, level);
    b.CreateStore(plain_seed ? plain_seed : tagged_.packNull(), nseed_slot);
    b.CreateBr(seed_done);

    b.SetInsertPoint(seed_done);
    return b.CreateLoad(ctx_.taggedValueType(), nseed_slot, "nest_seed_sel");
}

/**
 * @brief The unchanged seeding for a pass whose point is an ordinary value.
 *
 * Split out of seedForwardAndPush() by ESH-0402 so the nested-carrier probe can
 * select between this and the composed carrier without disturbing a single
 * instruction of the non-nested path.
 *
 * @param point_tagged the evaluation point as a tagged value.
 * @param level the perturbation level already loaded by the caller.
 * @return the seeded point as a tagged dual number or tower.
 */
llvm::Value* AutodiffCodegen::seedForwardAndPushCore(llvm::Value* point_tagged,
                                                     llvm::Value* level) {
    return seedForwardAndPushCorePlain(point_tagged, level);
}

llvm::Value* AutodiffCodegen::seedForwardAndPushCorePlain(llvm::Value* point_tagged,
                                                          llvm::Value* level) {
    auto& b = ctx_.builder();

    // ── Taylor-tower mode (ESH-0186): seed a heap tower {x0,1,0,...} of the
    // requested order under a fresh perturbation epoch instead of a jet. The
    // jet path below is untouched when adTowerMode_ == NONE (order <= 2). ──
    if (adTowerMode_ != TowerMode::NONE && adTowerOrder_) {
        llvm::Value* point_slot = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_point");
        llvm::Value* out_slot   = ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_seed_out");
        ctx_.builder().CreateStore(point_tagged, point_slot);
        ctx_.builder().CreateCall(getTaylorSeedFunc(ctx_),
            {getArenaPtr(), point_slot, adTowerOrder_, out_slot});
        // ESH-0190 (P5): mark the tower context active so a reverse-tape AD node
        // captured by the differentiated lambda is frozen to a dual-tower rather
        // than swallowed by the reverse tape. Popped in popAndExtractForward.
        towerCtxPush(adTowerOrder_);
        return ctx_.builder().CreateLoad(ctx_.taggedValueType(), out_slot, "twr_seeded");
    }

    // Push: the callee body runs one perturbation level deeper.
    adPertLevelStore(b.CreateAdd(level, llvm::ConstantInt::get(ctx_.int64Type(), 1)));

    // ESH-0117: seed slot by level — level 0 -> e1 (field 1), level 1 -> e2
    // (field 2), level 2 -> ep (field 4). The ep slot is the THIRD independent
    // nilpotent perturbation carried by the 8-jet, so THREE simultaneous
    // forward differentiations nest exactly (gradient-over-derivative-of-
    // derivative). We preserve the components the point already carries (so the
    // outer perturbations survive). level >= 3 exceeds the 3 independent
    // perturbation slots of the 8-jet and fails closed with a runtime error
    // instead of silently aliasing onto ep.
    llvm::Value* base = safeUnpackDualFromTagged(point_tagged); // 8-jet
    llvm::Value* is_l0 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* is_l1 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    llvm::Value* is_l2 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 2));
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);

    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock* l0bb   = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_e1", fn);
    llvm::BasicBlock* l1bb   = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_e2", fn);
    llvm::BasicBlock* lelse  = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_ep_chk", fn);
    llvm::BasicBlock* l2chk  = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_l2_chk", fn);
    llvm::BasicBlock* l2bb   = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_ep", fn);
    llvm::BasicBlock* lerrbb = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_overflow", fn);
    llvm::BasicBlock* mbb    = llvm::BasicBlock::Create(ctx_.context(), "fwd_seed_merge", fn);
    b.CreateCondBr(is_l0, l0bb, lelse);

    b.SetInsertPoint(l0bb);
    llvm::Value* s0 = b.CreateInsertValue(base, one, {kJetE1});
    b.CreateBr(mbb);
    llvm::BasicBlock* l0e = b.GetInsertBlock();

    b.SetInsertPoint(lelse);
    b.CreateCondBr(is_l1, l1bb, l2chk);

    b.SetInsertPoint(l1bb);
    llvm::Value* s1 = b.CreateInsertValue(base, one, {kJetE2});
    b.CreateBr(mbb);
    llvm::BasicBlock* l1e = b.GetInsertBlock();

    b.SetInsertPoint(l2chk);
    // Guard against kJetEp double-booking: if an outer reverse-mode lift already
    // occupies slot kJetEp (nonzero), refuse level-2 forward seeding via lerrbb
    // instead of silently conflating d/dx2 with d/d(reverse_seed).
    llvm::Value* existing_ep = b.CreateExtractValue(base, {kJetEp});
    llvm::Value* ep_is_free = b.CreateFCmpOEQ(
        existing_ep, llvm::ConstantFP::get(ctx_.doubleType(), 0.0));
    llvm::Value* can_seed_l2 = b.CreateAnd(is_l2, ep_is_free);
    b.CreateCondBr(can_seed_l2, l2bb, lerrbb);

    b.SetInsertPoint(l2bb);
    llvm::Value* s2 = b.CreateInsertValue(base, one, {kJetEp});  // reverse-seed companion slot
    b.CreateBr(mbb);
    llvm::BasicBlock* l2e = b.GetInsertBlock();

    b.SetInsertPoint(lerrbb);
    {
        llvm::FunctionType* fprintf_type = llvm::FunctionType::get(
            ctx_.int32Type(), {ctx_.ptrType(), ctx_.ptrType()}, true);
        llvm::FunctionCallee fprintf_fn = ctx_.module().getOrInsertFunction("fprintf", fprintf_type);
#ifdef _WIN32
        llvm::FunctionType* stream_type = llvm::FunctionType::get(ctx_.ptrType(), {}, false);
        llvm::FunctionCallee stderr_fn = ctx_.module().getOrInsertFunction(
            runtime::stderr_stream_symbol, stream_type);
        llvm::Value* stderr_val = b.CreateCall(stderr_fn, {});
#else
#ifdef __APPLE__
        const char* stderr_name = "__stderrp";
#else
        const char* stderr_name = "stderr";
#endif
        llvm::GlobalVariable* stderr_var = ctx_.module().getGlobalVariable(stderr_name);
        if (!stderr_var) {
            stderr_var = new llvm::GlobalVariable(ctx_.module(), ctx_.ptrType(), false,
                llvm::GlobalValue::ExternalLinkage, nullptr, stderr_name);
        }
        llvm::Value* stderr_val = b.CreateLoad(ctx_.ptrType(), stderr_var);
#endif
        llvm::Value* fmt_str = eshkol::llvm_compat::createGlobalString(
            b,
            "Error: forward-mode 8-jet perturbation level %lld exceeds maximum supported depth (3); "
            "use derivative-n or taylor for higher-order differentiation\n");
        b.CreateCall(fprintf_fn, {stderr_val, fmt_str, level});
        llvm::FunctionCallee abort_fn = ctx_.module().getOrInsertFunction(
            "abort", llvm::FunctionType::get(ctx_.voidType(), false));
        b.CreateCall(abort_fn);
        b.CreateUnreachable();
    }

    b.SetInsertPoint(mbb);
    llvm::PHINode* seeded = b.CreatePHI(ctx_.dualNumberType(), 3, "fwd_seeded");
    seeded->addIncoming(s0, l0e);
    seeded->addIncoming(s1, l1e);
    seeded->addIncoming(s2, l2e);
    return packDualToTagged(seeded);
}

/**
 * @brief Pop the runtime perturbation level and extract this level's derivative from a forward-mode result.
 *
 * Restores the outer perturbation level. In Taylor-tower mode, pops the tower
 * context and extracts either the k-th derivative (DERIV_N, threading any
 * reverse-seed tangent back onto the tape via eshkol_ad_mixed_record) or the
 * full coefficient list (COEFFS). Otherwise extracts from the 8-jet: detects
 * a Scheme-vector result (R -> R^n derivative, differentiating each element)
 * versus a scalar result, and — for the scalar case — reads the coefficient
 * for THIS level's perturbation slot (e1 at depth 0, recording an exact local
 * linearization on the outer reverse tape when one is live; a dual slice
 * carrying the remaining perturbations when nested).
 *
 * @param result_tagged the differentiated closure's raw tagged return value.
 * @param level the perturbation level saved by seedForwardAndPush, to restore.
 * @return the extracted derivative (or vector of derivatives), tagged.
 */
llvm::Value* AutodiffCodegen::popAndExtractForward(llvm::Value* result_tagged,
                                                 llvm::Value* level) {
    auto& b = ctx_.builder();
    auto* fn = b.GetInsertBlock()->getParent();
    auto* route = nestedRouteSlot_;
    if (auto it = nestedRouteByLevel_.find(level);
        it != nestedRouteByLevel_.end() && it->second &&
        it->second->getFunction() == fn &&
        !llvm::isa<llvm::Constant>(level))
        route = it->second;
    llvm::IRBuilder<> entry(&fn->getEntryBlock(), fn->getEntryBlock().begin());
    auto* result = entry.CreateAlloca(ctx_.taggedValueType(), nullptr, "complex_extract_result");
    auto* complex_bb = llvm::BasicBlock::Create(ctx_.context(), "extract_complex", fn);
    auto* scalar_bb = llvm::BasicBlock::Create(ctx_.context(), "extract_scalar", fn);
    auto* done = llvm::BasicBlock::Create(ctx_.context(), "extract_join", fn);
    b.CreateCondBr(b.CreateICmpEQ(tagged_.getBaseType(tagged_.getType(result_tagged)),
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_COMPLEX)), complex_bb, scalar_bb);

    b.SetInsertPoint(complex_bb);
    ComplexCodegen complex(ctx_, tagged_, mem_);
    auto* real = complex.componentTagged(result_tagged, false);
    auto* imag = complex.componentTagged(result_tagged, true);
    nestedRouteSlot_ = route;
    auto* real_derivative = popAndExtractForwardPlain(real, level);
    nestedRouteSlot_ = route;
    auto* imag_derivative = popAndExtractForwardPlain(imag, level, false);
    if (adTowerMode_ == TowerMode::COEFFS && adTowerOrder_) {
        auto* rs = entry.CreateAlloca(ctx_.taggedValueType());
        auto* is = entry.CreateAlloca(ctx_.taggedValueType());
        b.CreateStore(real_derivative, rs);
        b.CreateStore(imag_derivative, is);
        auto zip = ctx_.module().getOrInsertFunction("eshkol_complex_coefficients_zip",
            llvm::FunctionType::get(ctx_.voidType(),
                {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false));
        b.CreateCall(zip, {getArenaPtr(), rs, is, result});
    } else {
        b.CreateStore(complex.packCarrierComplex(
            adPointToDouble(real_derivative, "complex real derivative"),
            adPointToDouble(imag_derivative, "complex imaginary derivative"),
            real_derivative, imag_derivative), result);
    }
    b.CreateBr(done);

    b.SetInsertPoint(scalar_bb);
    nestedRouteSlot_ = route;
    b.CreateStore(popAndExtractForwardPlain(result_tagged, level), result);
    b.CreateBr(done);
    b.SetInsertPoint(done);
    nestedRouteSlot_ = nullptr;
    return b.CreateLoad(ctx_.taggedValueType(), result);
}

llvm::Value* AutodiffCodegen::popAndExtractForwardPlain(llvm::Value* result_tagged,
                                                       llvm::Value* level, bool pop_context) {
    auto& b = ctx_.builder();

    // ── ESH-0402: nested-carrier extraction (ledger SW-03/SW-04) ────────────
    // The route recorded at the matching seed site says how this pass composed
    // with the enclosing one. NONE (no nesting) and CARRY_JET (the enclosing
    // 8-jet rides this tower's tangent, which the tower arm's existing
    // has-tangent branch already hands back correctly) fall through to the
    // unchanged extraction; RIDE and CARRY_TWR need the result restated in the
    // ENCLOSING pass's carrier, which only the runtime can build.
    llvm::AllocaInst* route_slot = nestedRouteSlot_;
    nestedRouteSlot_ = nullptr;
    if (route_slot && b.GetInsertBlock() && b.GetInsertBlock()->getParent()) {
        llvm::Function* xfn = b.GetInsertBlock()->getParent();
        llvm::AllocaInst* xres_slot;
        llvm::AllocaInst* xin_slot;
        llvm::AllocaInst* xout_slot;
        {
            llvm::IRBuilder<> eb(&xfn->getEntryBlock(), xfn->getEntryBlock().begin());
            xres_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_ex_res");
            xin_slot  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_ex_in");
            xout_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nest_ex_out");
        }
        llvm::Value* route = b.CreateLoad(ctx_.int64Type(), route_slot, "nest_route_ld");
        llvm::Value* needs_nested = b.CreateICmpNE(route,
            llvm::ConstantInt::get(ctx_.int64Type(), ESH_AD_NEST_NONE));

        llvm::BasicBlock* xnest_bb = llvm::BasicBlock::Create(ctx_.context(), "nest_extract", xfn);
        llvm::BasicBlock* xcore_bb = llvm::BasicBlock::Create(ctx_.context(), "nest_ex_core", xfn);
        llvm::BasicBlock* xdone_bb = llvm::BasicBlock::Create(ctx_.context(), "nest_ex_done", xfn);
        b.CreateCondBr(needs_nested, xnest_bb, xcore_bb);

        b.SetInsertPoint(xnest_bb);
        adPertLevelStore(level);
        if (pop_context) towerCtxPop();   // paired with the push in seedForwardAndPushPlain
        b.CreateStore(result_tagged, xin_slot);
        llvm::Value* x_order = (adTowerMode_ != TowerMode::NONE && adTowerOrder_)
            ? adTowerOrder_ : llvm::ConstantInt::get(ctx_.int32Type(), 1);
        llvm::Value* want_list = llvm::ConstantInt::get(ctx_.int32Type(),
            (adTowerMode_ == TowerMode::COEFFS && adTowerOrder_) ? 1 : 0);
        b.CreateCall(getAdNestedExtractFunc(ctx_),
            {getArenaPtr(), xin_slot, route, x_order, want_list, xout_slot});
        b.CreateStore(b.CreateLoad(ctx_.taggedValueType(), xout_slot), xres_slot);
        b.CreateBr(xdone_bb);

        b.SetInsertPoint(xcore_bb);
        llvm::Value* core_res = popAndExtractForwardCore(result_tagged, level, pop_context);
        b.CreateStore(core_res ? core_res : tagged_.packNull(), xres_slot);
        b.CreateBr(xdone_bb);

        b.SetInsertPoint(xdone_bb);
        return b.CreateLoad(ctx_.taggedValueType(), xres_slot, "nest_ex_sel");
    }
    return popAndExtractForwardCore(result_tagged, level, pop_context);
}

/**
 * @brief The unchanged extraction for a pass whose point was an ordinary value.
 *
 * Split out of popAndExtractForward() by ESH-0402 so the nested-carrier arm can
 * be selected without disturbing a single instruction of the non-nested path.
 *
 * @param result_tagged the differentiated closure's raw tagged return value.
 * @param level the perturbation level saved by seedForwardAndPush, to restore.
 * @return the extracted derivative (or vector of derivatives), tagged.
 */
llvm::Value* AutodiffCodegen::popAndExtractForwardCore(llvm::Value* result_tagged,
                                                       llvm::Value* level, bool pop_context) {
    return popAndExtractForwardCorePlain(result_tagged, level, pop_context);
}

llvm::Value* AutodiffCodegen::popAndExtractForwardCorePlain(llvm::Value* result_tagged,
                                                            llvm::Value* level, bool pop_context) {
    auto& b = ctx_.builder();
    // Pop: restore the level the outer context expects.
    adPertLevelStore(level);

    // ── Taylor-tower mode (ESH-0186): extract from the heap tower returned by
    // the differentiated function. DERIV_N -> f^(k)=k!*c[k] (a double); COEFFS
    // -> the K+1-element coefficient list. Short-circuits the jet R->Rⁿ logic. ──
    if (adTowerMode_ == TowerMode::DERIV_N && adTowerOrder_) {
        if (pop_context) towerCtxPop();
        llvm::Value* res_slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_res");
        llvm::Value* out_slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_extract_out");
        b.CreateStore(result_tagged, res_slot);
        llvm::Value* d = b.CreateCall(getTaylorExtractFunc(ctx_), {res_slot, adTowerOrder_});
        // ── ESH-0190 (P5) reverse-over-Taylor: if the returned tower carries a
        // seed tangent (an outer gradient's seed flowed into f^(k)), extract
        // dseed = d(f^(k))/d(seed) and thread it back to the outer pass:
        //   • reverse tape live  → record an exact local linearization via the
        //     SAME eshkol_ad_mixed_record hook used by the order-≤2 jet path;
        //   • forward (no tape)  → return a jet {value, dseed·e1} the outer
        //     forward extraction reads. ──
        llvm::Value* has_tan = b.CreateCall(getTaylorHasTangentFunc(ctx_), {res_slot});
        llvm::Value* has_tan_b = b.CreateICmpNE(has_tan, llvm::ConstantInt::get(ctx_.int32Type(), 0));
        llvm::Function* fn = b.GetInsertBlock()->getParent();
        llvm::BasicBlock* tan_bb   = llvm::BasicBlock::Create(ctx_.context(), "twr_tan", fn);
        llvm::BasicBlock* plain_bb = llvm::BasicBlock::Create(ctx_.context(), "twr_plain", fn);
        llvm::BasicBlock* done_bb  = llvm::BasicBlock::Create(ctx_.context(), "twr_done", fn);
        b.CreateCondBr(has_tan_b, tan_bb, plain_bb);

        // plain: no seed dependence → the bare k-th derivative.
        // ESH-0191 (P6): extract through the tagged out-param so an EXACT
        // tower's f^(n)=n!*c[n] stays an exact int64/bignum/rational tagged
        // value (`(exact? (derivative-n f x n))` => #t) instead of being
        // forced to double; COEFF_F64 towers are unaffected (still a tagged
        // double, same numeric result as before).
        b.SetInsertPoint(plain_bb);
        b.CreateCall(getTaylorExtractTaggedFunc(ctx_), {getArenaPtr(), res_slot, adTowerOrder_, out_slot});
        llvm::Value* plain_res = b.CreateLoad(ctx_.taggedValueType(), out_slot, "twr_extracted");
        b.CreateBr(done_bb);
        llvm::BasicBlock* plain_exit = b.GetInsertBlock();

        // tangent: the pass carries the reverse-seed companion (P5), so
        // dseed = k! * tangent[k] reaches the enclosing gradient: recorded as
        // an exact local linearisation on a live tape, or as a jet
        // {f^(k), dseed} for the forward gradient.
        b.SetInsertPoint(tan_bb);
        llvm::Value* dseed = b.CreateCall(getTaylorExtractTangentFunc(ctx_), {res_slot, adTowerOrder_});
        llvm::AllocaInst* tan_value_slot = b.CreateAlloca(
            ctx_.taggedValueType(), nullptr, "twr_tan_value");
        llvm::AllocaInst* tan_dseed_slot = b.CreateAlloca(
            ctx_.taggedValueType(), nullptr, "twr_tan_dseed");
        b.CreateCall(getTaylorExtractTaggedFunc(ctx_),
                     {getArenaPtr(), res_slot, adTowerOrder_, tan_value_slot});
        b.CreateCall(getTaylorExtractTangentTaggedFunc(ctx_),
                     {getArenaPtr(), res_slot, adTowerOrder_, tan_dseed_slot});
        llvm::Value* tan_res = nullptr;
        if (ctx_.currentAdTape()) {
            llvm::FunctionCallee mixed_rec = ctx_.module().getOrInsertFunction(
                "eshkol_ad_mixed_record_tagged",
                llvm::FunctionType::get(ctx_.ptrType(),
                    {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false));
            llvm::Value* arena_ptr = getArenaPtr();
            llvm::Value* tape_ptr = b.CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
            llvm::Value* node = b.CreateCall(mixed_rec, {arena_ptr, tape_ptr,
                                                         tan_value_slot, tan_dseed_slot});
            llvm::Value* node_ok = b.CreateICmpNE(node,
                llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context())));
            llvm::BasicBlock* rec_bb = llvm::BasicBlock::Create(ctx_.context(), "twr_rec", fn);
            llvm::BasicBlock* jet_bb = llvm::BasicBlock::Create(ctx_.context(), "twr_jet", fn);
            llvm::BasicBlock* tmrg = llvm::BasicBlock::Create(ctx_.context(), "twr_tmrg", fn);
            b.CreateCondBr(node_ok, rec_bb, jet_bb);
            b.SetInsertPoint(rec_bb);
            llvm::Value* rec_v = tagged_.packPtr(node, ESHKOL_VALUE_CALLABLE);
            b.CreateBr(tmrg);
            llvm::BasicBlock* rec_exit = b.GetInsertBlock();
            b.SetInsertPoint(jet_bb);
            llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
            llvm::Value* jet_v = packDualToTagged(makeDual8(ctx_, d, dseed, zero, zero, zero, zero, zero, zero));
            b.CreateBr(tmrg);
            llvm::BasicBlock* jet_exit = b.GetInsertBlock();
            b.SetInsertPoint(tmrg);
            llvm::PHINode* tsel = b.CreatePHI(ctx_.taggedValueType(), 2, "twr_tan_sel");
            tsel->addIncoming(rec_v, rec_exit);
            tsel->addIncoming(jet_v, jet_exit);
            tan_res = tsel;
        } else {
            llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
            tan_res = packDualToTagged(makeDual8(ctx_, d, dseed, zero, zero, zero, zero, zero, zero));
        }
        b.CreateBr(done_bb);
        llvm::BasicBlock* tan_exit = b.GetInsertBlock();

        b.SetInsertPoint(done_bb);
        llvm::PHINode* dres = b.CreatePHI(ctx_.taggedValueType(), 2, "twr_deriv_res");
        dres->addIncoming(plain_res, plain_exit);
        dres->addIncoming(tan_res, tan_exit);
        return dres;
    }
    if (adTowerMode_ == TowerMode::COEFFS && adTowerOrder_) {
        if (pop_context) towerCtxPop();
        llvm::Value* res_slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_res");
        llvm::Value* out_slot = b.CreateAlloca(ctx_.taggedValueType(), nullptr, "twr_list_out");
        b.CreateStore(result_tagged, res_slot);
        llvm::Value* coeff_tape = llvm::ConstantPointerNull::get(ctx_.ptrType());
        if (ctx_.currentAdTape())
            coeff_tape = b.CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
        b.CreateCall(getTaylorCoeffsFunc(ctx_),
                     {getArenaPtr(), res_slot, adTowerOrder_, coeff_tape, out_slot});
        return b.CreateLoad(ctx_.taggedValueType(), out_slot, "twr_coeffs");
    }

    // A holomorphic complex result carries one tagged tangent per component.
    // At the ordinary (non-tower) derivative level, return those two tangent
    // components as a plain complex value (SW-191).
    llvm::Value* result_base_type = tagged_.getBaseType(tagged_.getType(result_tagged));
    if (auto *ci = llvm::dyn_cast<llvm::ConstantInt>(result_base_type);
        ci && ci->getZExtValue() == ESHKOL_VALUE_COMPLEX) {
        ComplexCodegen complex(ctx_, tagged_, mem_);
        llvm::Value* rr = complex.componentTagged(result_tagged, false);
        llvm::Value* ri = complex.componentTagged(result_tagged, true);
        llvm::Value* rd = safeUnpackDualFromTagged(rr);
        llvm::Value* id = safeUnpackDualFromTagged(ri);
        llvm::Value* real_deriv = dualField(ctx_, rd, 1);
        llvm::Value* imag_deriv = dualField(ctx_, id, 1);
        return complex.packComplexToTagged(complex.createComplex(real_deriv, imag_deriv));
    }

    llvm::Function* fn = b.GetInsertBlock()->getParent();

    llvm::AllocaInst* jt_sel;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        jt_sel = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "jet_extract_sel_slot");
    }
    llvm::BasicBlock* jt_done_bb  = llvm::BasicBlock::Create(ctx_.context(), "jet_extract_done", fn);

    // ── R → Rⁿ: vector-valued derivative ────────────────────────────────
    // A function like (lambda (t) (vector (* t t) (* t t t))) returns a scheme
    // VECTOR whose elements are duals (each (* t …) carries its own tangent).
    // The scalar extraction below would read the vector POINTER as a double and
    // silently return 0. Detect a scheme-vector result and differentiate each
    // component, returning a vector of per-component derivatives. (A raw-double
    // tensor cannot carry the tangent, so only (vector ...) results are
    // supported here; a tensor result falls through to the scalar path.)
    llvm::AllocaInst* nd_slot;
    llvm::AllocaInst* nd_taylor_in;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        nd_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fwd_ex_nd_slot");
        nd_taylor_in = eb.CreateAlloca(ctx_.taggedValueType(), nullptr,
                                      "fwd_ex_taylor_in");
    }
    llvm::BasicBlock* nd_dispatch = llvm::BasicBlock::Create(
        ctx_.context(), "fwd_ex_dispatch", fn);
    llvm::BasicBlock* nd_done = llvm::BasicBlock::Create(
        ctx_.context(), "fwd_ex_nd_done", fn);
    // ADR-0027: a Taylor carrier never reaches a jet pass's extraction -- a
    // pass nested in a tower level runs as a level and is extracted by the
    // runtime. A carrier arriving here escaped its pass; the runtime raises
    // rather than read it as a constant.
    b.CreateStore(result_tagged, nd_taylor_in);
    b.CreateCall(ctx_.module().getOrInsertFunction(
            "eshkol_ad_jet_result_check",
            llvm::FunctionType::get(ctx_.voidType(), {ctx_.ptrType()}, false)),
        {nd_taylor_in});
    b.CreateBr(nd_dispatch);

    b.SetInsertPoint(nd_dispatch);
    llvm::Value* nd_base = tagged_.getBaseType(tagged_.getType(result_tagged));
    llvm::Value* nd_is_heap = b.CreateICmpEQ(nd_base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    llvm::BasicBlock* nd_check  = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_check", fn);
    llvm::BasicBlock* nd_vec    = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_vec", fn);
    llvm::BasicBlock* nd_scalar = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_scalar", fn);
    b.CreateCondBr(nd_is_heap, nd_check, nd_scalar);

    // Is the heap object a collection this pass can differentiate component by
    // component? A scheme vector is read where it lies. A tensor is first read
    // out as a scheme vector of its elements, because ADR-0058 gives a tensor
    // three tagged element types — a jet tensor among them — and `gradient`
    // answers with one of those at a vector point. Without this a pass nested
    // in another pass met its inner answer as a tensor, fell to the scalar
    // extraction, and the point coercion refused the collection by name.
    llvm::AllocaInst* nd_vec_ptr_slot;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        nd_vec_ptr_slot = eb.CreateAlloca(ctx_.ptrType(), nullptr, "fwd_ex_nd_vec_ptr");
    }
    llvm::BasicBlock* nd_tensor = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_tensor", fn);

    b.SetInsertPoint(nd_check);
    llvm::Value* nd_is_vec = tagged_.checkHeapSubtype(
        result_tagged, HEAP_SUBTYPE_VECTOR);
    llvm::Value* nd_is_tensor = tagged_.checkHeapSubtype(
        result_tagged, HEAP_SUBTYPE_TENSOR);
    b.CreateStore(tagged_.unpackPtr(result_tagged), nd_vec_ptr_slot);
    b.CreateCondBr(nd_is_vec, nd_vec, nd_tensor);

    // Tensor result: read its elements out as a scheme vector, keeping each
    // element's own tag so a jet element arrives as a jet. A result the helper
    // declines (no tensor, or no arena) takes the scalar extraction, which
    // reports it rather than reading it as a number.
    b.SetInsertPoint(nd_tensor);
    {
        llvm::Value* nd_tensor_arena = getArenaPtr();
        llvm::FunctionCallee to_svec = ctx_.module().getOrInsertFunction(
            "eshkol_tensor_to_svec",
            llvm::FunctionType::get(ctx_.ptrType(), {ctx_.ptrType(), ctx_.ptrType()}, false));
        llvm::Value* nd_svec = b.CreateCall(to_svec, {nd_tensor_arena, nd_taylor_in},
                                            "fwd_ex_tensor_svec");
        b.CreateStore(nd_svec, nd_vec_ptr_slot);
        llvm::Value* nd_svec_ok = b.CreateAnd(
            nd_is_tensor,
            b.CreateICmpNE(nd_svec, llvm::ConstantPointerNull::get(
                llvm::cast<llvm::PointerType>(ctx_.ptrType()))));
        b.CreateCondBr(nd_svec_ok, nd_vec, nd_scalar);
    }

    // Vector path: build a scheme vector of per-component derivatives.
    b.SetInsertPoint(nd_vec);
    {
        llvm::Value* nd_ptr = b.CreateLoad(ctx_.ptrType(), nd_vec_ptr_slot, "fwd_ex_nd_ptr");
        llvm::Value* nd_is_l0 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 0));
        llvm::Value* nd_is_l1 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 1));
        llvm::Value* nd_zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
        llvm::Value* nd_len = b.CreateLoad(ctx_.int64Type(), nd_ptr);
        llvm::Value* nd_src8 = b.CreateGEP(ctx_.int8Type(), nd_ptr,
            llvm::ConstantInt::get(ctx_.int64Type(), 8));
        llvm::Value* nd_src = b.CreatePointerCast(nd_src8, ctx_.ptrType());
        llvm::Value* nd_arena = getArenaPtr();
        llvm::Value* nd_out = b.CreateCall(mem_.getArenaAllocateVectorWithHeader(), {nd_arena, nd_len});
        b.CreateStore(nd_len, nd_out);
        llvm::Value* nd_out8 = b.CreateGEP(ctx_.int8Type(), nd_out,
            llvm::ConstantInt::get(ctx_.int64Type(), 8));
        llvm::Value* nd_out_elems = b.CreatePointerCast(nd_out8, ctx_.ptrType());

        llvm::BasicBlock* nd_cond = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_cond", fn);
        llvm::BasicBlock* nd_body = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_body", fn);
        llvm::BasicBlock* nd_end  = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nd_end", fn);
        llvm::AllocaInst* nd_i;
        {
            llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
            nd_i = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fwd_ex_nd_i");
        }
        b.CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), nd_i);
        b.CreateBr(nd_cond);

        b.SetInsertPoint(nd_cond);
        llvm::Value* nd_iv = b.CreateLoad(ctx_.int64Type(), nd_i);
        b.CreateCondBr(b.CreateICmpULT(nd_iv, nd_len), nd_body, nd_end);

        b.SetInsertPoint(nd_body);
        llvm::Value* nd_elem = b.CreateLoad(ctx_.taggedValueType(),
            b.CreateGEP(ctx_.taggedValueType(), nd_src, nd_iv));
        llvm::Value* nd_ed = safeUnpackDualFromTagged(nd_elem); // 8-jet
        // level 0 → scalar derivative a1; nested → dual slice carrying the
        // ep-derivative (ESH-0117): value {a2,a12,0,0}, ep-deriv {ap2,ap12,0,0}
        // where ap* are the incoming ep-derivative 4-jet (fields 6,7).
        llvm::Value* nd_scalar_elem = tagged_.packDouble(dualField(ctx_, nd_ed, 1));
        llvm::Value* nd_slice_elem = packDualToTagged(makeDual8(ctx_,
            dualField(ctx_, nd_ed, 2), dualField(ctx_, nd_ed, 3), nd_zero, nd_zero,
            dualField(ctx_, nd_ed, 6), dualField(ctx_, nd_ed, 7), nd_zero, nd_zero));
        // level>=2: d/dep slice (value 4-jet = fields 4..7).
        llvm::Value* nd_slice_ep_elem = packDualToTagged(makeDual8(ctx_,
            dualField(ctx_, nd_ed, 4), dualField(ctx_, nd_ed, 5),
            dualField(ctx_, nd_ed, 6), dualField(ctx_, nd_ed, 7),
            nd_zero, nd_zero, nd_zero, nd_zero));
        llvm::Value* nd_elem_out = b.CreateSelect(nd_is_l0, nd_scalar_elem,
            b.CreateSelect(nd_is_l1, nd_slice_elem, nd_slice_ep_elem));
        b.CreateStore(nd_elem_out, b.CreateGEP(ctx_.taggedValueType(), nd_out_elems, nd_iv));
        b.CreateStore(b.CreateAdd(nd_iv, llvm::ConstantInt::get(ctx_.int64Type(), 1)), nd_i);
        b.CreateBr(nd_cond);

        b.SetInsertPoint(nd_end);
        llvm::Value* nd_out_int = b.CreatePtrToInt(nd_out, ctx_.int64Type());
        b.CreateStore(tagged_.packPtr(nd_out_int, ESHKOL_VALUE_HEAP_PTR), nd_slot);
        b.CreateBr(nd_done);
    }

    // Scalar path: original extraction.
    b.SetInsertPoint(nd_scalar);

    llvm::Value* rd = safeUnpackDualFromTagged(result_tagged); // 8-jet
    llvm::Value* is_l0 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* is_l1 = b.CreateICmpEQ(level, llvm::ConstantInt::get(ctx_.int64Type(), 1));
    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // ESH-0117: extract w.r.t. THIS level's perturbation slot:
    //   level 0 -> d/de1 (scalar, + reverse-tape mixed_record if live)
    //   level 1 -> d/de2 (dual slice in remaining e1/ep perturbations)
    //   level>=2 -> d/dep (dual slice in remaining e1/e2 perturbations)
    llvm::BasicBlock* x0bb  = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_scalar", fn);
    llvm::BasicBlock* xelse = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_nz_chk", fn);
    llvm::BasicBlock* x1bb  = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_slice_e2", fn);
    llvm::BasicBlock* x2bb  = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_slice_ep", fn);
    llvm::BasicBlock* mbb   = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_merge", fn);
    b.CreateCondBr(is_l0, x0bb, xelse);

    // level 0: scalar derivative = tangent (e1 component), packed as a double.
    //
    // ESH-0093: when this derivative ran INSIDE a reverse-mode gradient pass
    // (an outer tape is live and the pass published an active seed variable),
    // captured tape nodes were jet-lifted with e2 = 1 on the seed
    // (maybeJetLiftTapeOperand), so the e1e2 coefficient a12 is
    // d(derivative-result)/d(seed). Record the result on the outer tape as an
    // exact local linearization (eshkol_ad_mixed_record) and return that AD
    // node so the outer backward pass sees the dependency. When there is no
    // tape / no seed / no dependency the helper returns null and the plain
    // scalar path below is used — identical to the previous behavior.
    b.SetInsertPoint(x0bb);
    llvm::Value* a1 = dualField(ctx_, rd, 1);
    // ESH-0117: the reverse-seed dependence of this derivative's value is the
    // e1·ep coefficient = d(d/de1)/dep, i.e. the ep-derivative jet's e1 slot
    // (field 5) — NOT the forward mixed term e1·e2 (field 3). The ep-derivative
    // dimension carries the dependence through ANY forward nesting depth, so
    // this is correct for both single-forward (gofd) and 2-level nested
    // (gofdofd) inners; the old e2-seed hack could only reach depth 1.
    llvm::Value* a12 = dualField(ctx_, rd, 5);
    llvm::Value* scalar_res = tagged_.packDouble(a1);
    if (ctx_.currentAdTape()) {
        llvm::FunctionCallee mixed_rec = ctx_.module().getOrInsertFunction(
            "eshkol_ad_mixed_record",
            llvm::FunctionType::get(ctx_.ptrType(),
                {ctx_.ptrType(), ctx_.ptrType(), ctx_.doubleType(), ctx_.doubleType()},
                false));
        llvm::Value* arena_ptr = getArenaPtr();
        llvm::Value* tape_ptr = b.CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
        llvm::Value* rec_node = b.CreateCall(mixed_rec, {arena_ptr, tape_ptr, a1, a12});
        llvm::Value* rec_valid = b.CreateICmpNE(rec_node,
            llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context())));
        llvm::BasicBlock* rec_bb = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_mixed_rec", fn);
        llvm::BasicBlock* x0m = llvm::BasicBlock::Create(ctx_.context(), "fwd_ex_scalar_merge", fn);
        llvm::BasicBlock* plain_exit = b.GetInsertBlock();
        b.CreateCondBr(rec_valid, rec_bb, x0m);

        b.SetInsertPoint(rec_bb);
        llvm::Value* node_res = tagged_.packPtr(rec_node, ESHKOL_VALUE_CALLABLE);
        llvm::BasicBlock* rec_exit = b.GetInsertBlock();
        b.CreateBr(x0m);

        b.SetInsertPoint(x0m);
        llvm::PHINode* sel = b.CreatePHI(ctx_.taggedValueType(), 2, "fwd_ex_scalar_sel");
        sel->addIncoming(scalar_res, plain_exit);
        sel->addIncoming(node_res, rec_exit);
        scalar_res = sel;
    }
    b.CreateBr(mbb);
    llvm::BasicBlock* x0e = b.GetInsertBlock();

    // nested: d/de2 (...) = a2 + a12 e1, returned as a dual so an enclosing
    // derivative/gradient reads its e1 coefficient (= the mixed 2nd-order term).
    // ESH-0117: also project the ep-derivative jet through d/de2 so the enclosing
    // (outer) derivative still sees the reverse-seed dependence: value slice
    // {a2,a12,0,0}, ep-deriv slice {d(a2)/dep, d(a12)/dep, 0, 0} = fields {6,7}.
    // For gofdofd the outer then reads this slice's field-5 (= inner field 7,
    // the e1·e2·ep triple coefficient) as its dseed — the second-order tape link.
    b.SetInsertPoint(xelse);
    b.CreateCondBr(is_l1, x1bb, x2bb);

    b.SetInsertPoint(x1bb);
    llvm::Value* slice = packDualToTagged(
        makeDual8(ctx_, dualField(ctx_, rd, 2), dualField(ctx_, rd, 3), zero, zero,
                  dualField(ctx_, rd, 6), dualField(ctx_, rd, 7), zero, zero));
    b.CreateBr(mbb);
    llvm::BasicBlock* x1e = b.GetInsertBlock();

    // level >= 2: d/dep. In the 8-jet {1,e1,e2,ep,e1e2,e1ep,e2ep,e1e2ep}
    // (fields 0..7), d/dep maps each ep-containing monomial to its ep-free part:
    //   ep(f4)->1, e1ep(f5)->e1, e2ep(f6)->e2, e1e2ep(f7)->e1e2.
    // So the remaining slice's value 4-jet {1,e1,e2,e1e2} = fields {4,5,6,7}.
    // The outer forward level then reads its e1/e2 coefficients as usual.
    b.SetInsertPoint(x2bb);
    llvm::Value* slice_ep = packDualToTagged(
        makeDual8(ctx_, dualField(ctx_, rd, 4), dualField(ctx_, rd, 5),
                  dualField(ctx_, rd, 6), dualField(ctx_, rd, 7),
                  zero, zero, zero, zero));
    b.CreateBr(mbb);
    llvm::BasicBlock* x2e = b.GetInsertBlock();

    b.SetInsertPoint(mbb);
    llvm::PHINode* res = b.CreatePHI(ctx_.taggedValueType(), 3, "fwd_extracted");
    res->addIncoming(scalar_res, x0e);
    res->addIncoming(slice, x1e);
    res->addIncoming(slice_ep, x2e);
    b.CreateStore(res, nd_slot);
    b.CreateBr(nd_done);

    // Final merge of the scalar and vector (R→Rⁿ) extraction paths.
    b.SetInsertPoint(nd_done);
    b.CreateStore(b.CreateLoad(ctx_.taggedValueType(), nd_slot), jt_sel);
    b.CreateBr(jt_done_bb);

    // ESH-0412 merge: the tower restatement, or the unchanged jet extraction.
    b.SetInsertPoint(jt_done_bb);
    return b.CreateLoad(ctx_.taggedValueType(), jt_sel, "jet_extract_sel");
}

// ===== ESH-0093: jet-lift reverse-tape operands inside forward-mode AD =====
// While a forward-mode derivative/gradient pass is live (__ad_pert_level > 0),
// a reverse-tape AD node reaching scalar arithmetic must NOT be recorded on
// the tape (that path drops the forward tangent — the mixed-mode bug).
// Instead it is frozen to its value as a dual number, and — when it is the
// gradient pass's published active seed variable (eshkol_ad_seed_flag) — its
// ep-DERIVATIVE slot (field 4, d(value)/dep) is seeded with 1.0.
//
// ESH-0117: the ep-derivative is a SEPARATE jet dimension from the two forward
// perturbation slots e1/e2, so it survives arbitrary forward nesting depth.
// (The previous mechanism seeded the e2 slot, which collided with the inner
// forward perturbation at 2-level nesting — gradient over derivative-of-
// derivative — and had to be masked off at level != 1, losing the dependency.)
// The 8-jet now carries d(result 4-jet)/d(seed) through any depth; the outer
// derivative's popAndExtractForward reads the surviving e1·ep coefficient and
// records the dependency back onto the tape (eshkol_ad_mixed_record).
// ESH-0190 (P5): freeze a reverse-tape AD node into a dual-tower constant while
// a Taylor-tower differentiation is active, so the tower kernel (not the reverse
// tape) consumes it. The lifted constant carries value {node->value,0,…} and
// seed tangent {seed_flag,0,…}; its first-order dependence on the active
// gradient seed then propagates through the tower recurrences and is read back
// at popAndExtractForward via eshkol_ad_mixed_record. No-op unless a tower pass
// is live AND the operand is a reverse-tape AD node.
/**
 * @brief Freeze a reverse-tape AD node into a dual-tower constant while a Taylor-tower differentiation is active (ESH-0190/P5).
 *
 * No-op unless the tower-active depth counter is > 0 AND the operand is a
 * CALLABLE tagged value that is actually an AD-node (subtype-checked before
 * dereferencing). When both hold, calls eshkol_taylor_lift_ad_node so the
 * tower kernel's recurrences (not the reverse tape) consume the operand.
 *
 * @param operand_tagged candidate operand tagged value.
 * @return the operand unchanged, or the lifted dual-tower tagged value.
 */
llvm::Value* AutodiffCodegen::towerLiftOperand(llvm::Value* operand_tagged) {
    if (!operand_tagged || operand_tagged->getType() != ctx_.taggedValueType())
        return operand_tagged;
    llvm::GlobalVariable* active_g = ctx_.adTowerActive();
    llvm::GlobalVariable* order_g  = ctx_.adTowerOrder();
    if (!active_g || !order_g) return operand_tagged;
    auto& b = ctx_.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();

    // result slot (defaults to the unchanged operand).
    llvm::AllocaInst* slot;
    llvm::AllocaInst* out_slot;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twrlift_slot");
        out_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "twrlift_out");
    }
    b.CreateStore(operand_tagged, slot);

    llvm::Value* depth = b.CreateLoad(ctx_.int64Type(), active_g, "twr_active");
    llvm::Value* twr_on = b.CreateICmpSGT(depth, llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* base = tagged_.getBaseType(tagged_.getType(operand_tagged));
    llvm::Value* is_callable = b.CreateICmpEQ(base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* cand = b.CreateAnd(twr_on, is_callable);

    llvm::BasicBlock* sub_bb  = llvm::BasicBlock::Create(ctx_.context(), "twrlift_sub", fn);
    llvm::BasicBlock* lift_bb = llvm::BasicBlock::Create(ctx_.context(), "twrlift_lift", fn);
    llvm::BasicBlock* done_bb = llvm::BasicBlock::Create(ctx_.context(), "twrlift_done", fn);
    b.CreateCondBr(cand, sub_bb, done_bb);

    // CALLABLE: confirm it is an AD node (subtype check dereferences the header).
    b.SetInsertPoint(sub_bb);
    llvm::Value* is_ad = tagged_.checkCallableSubtype(operand_tagged, CALLABLE_SUBTYPE_AD_NODE);
    b.CreateCondBr(is_ad, lift_bb, done_bb);

    // Lift via the runtime helper (reads node->value + seed_flag).
    b.SetInsertPoint(lift_bb);
    llvm::Value* node_ptr = tagged_.unpackPtr(operand_tagged);
    llvm::Value* order32 = b.CreateIntCast(
        b.CreateLoad(ctx_.int64Type(), order_g, "twr_order"), ctx_.int32Type(), true);
    b.CreateCall(getTaylorLiftAdNodeFunc(ctx_), {getArenaPtr(), node_ptr, order32, out_slot});
    b.CreateStore(b.CreateLoad(ctx_.taggedValueType(), out_slot), slot);
    b.CreateBr(done_bb);

    b.SetInsertPoint(done_bb);
    return b.CreateLoad(ctx_.taggedValueType(), slot, "twrlift_result");
}

/**
 * @brief Freeze a reverse-tape AD node into a forward-mode dual jet while a forward derivative/gradient pass is live (ESH-0093).
 *
 * First delegates to towerLiftOperand (Taylor-tower mode takes priority).
 * Otherwise, gated on the runtime perturbation level being > 0 and the
 * operand being an AD-node CALLABLE: lifts it to value 4-jet
 * {node->value,0,0,0} with ep-derivative 4-jet {seed_flag,0,0,0}, where
 * seed_flag is 1.0 iff this node is the active reverse-mode seed
 * (eshkol_ad_seed_flag). The ep slot is an independent jet dimension so the
 * dependency survives arbitrary forward nesting depth (ESH-0117), unlike the
 * historical e2-slot hack it replaced.
 *
 * @param operand_tagged candidate operand tagged value.
 * @return the operand unchanged, or a lifted dual-number tagged value.
 */
llvm::Value* AutodiffCodegen::maybeJetLiftTapeOperand(llvm::Value* operand_tagged) {
    if (!operand_tagged || operand_tagged->getType() != ctx_.taggedValueType())
        return operand_tagged;
    // ESH-0190 (P5): reverse-over-Taylor. When a tower differentiation is live,
    // freeze a reverse-tape AD node into a dual-tower FIRST, so the tower
    // arithmetic consumes it instead of the reverse tape swallowing the tower.
    // If it lifts, the operand is now a HEAP_PTR tower and the jet gate below is
    // a no-op; if not, the operand is unchanged and the jet path runs as before.
    operand_tagged = towerLiftOperand(operand_tagged);
    auto& b = ctx_.builder();

    // Cheap gate first: no live forward perturbation → no lifting (this is the
    // path all non-AD code takes; a single global load + compare).
    llvm::Value* level = adPertLevelLoad();
    llvm::Value* pert_active = b.CreateICmpSGT(level,
        llvm::ConstantInt::get(ctx_.int64Type(), 0));
    llvm::Value* base = tagged_.getBaseType(tagged_.getType(operand_tagged));
    llvm::Value* is_callable = b.CreateICmpEQ(base,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    llvm::Value* candidate = b.CreateAnd(pert_active, is_callable);

    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::BasicBlock* check_bb = llvm::BasicBlock::Create(ctx_.context(), "jetlift_check", fn);
    llvm::BasicBlock* lift_bb = llvm::BasicBlock::Create(ctx_.context(), "jetlift_lift", fn);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "jetlift_merge", fn);
    llvm::BasicBlock* entry_exit = b.GetInsertBlock();
    b.CreateCondBr(candidate, check_bb, merge_bb);

    // CALLABLE: confirm it is actually an AD node (subtype check dereferences
    // the header, so it must be behind the CALLABLE branch).
    b.SetInsertPoint(check_bb);
    llvm::Value* is_ad = tagged_.checkCallableSubtype(operand_tagged, CALLABLE_SUBTYPE_AD_NODE);
    llvm::BasicBlock* check_exit = b.GetInsertBlock(); // subtype check adds blocks
    b.CreateCondBr(is_ad, lift_bb, merge_bb);

    // Lift: value 4-jet = {node->value, 0, 0, 0}; ep-derivative 4-jet =
    // {seed_flag, 0, 0, 0} — i.e. field 4 (d(value)/dep) = 1.0 iff this node IS
    // the active reverse seed. seed_flag comes from the runtime (thread-local
    // __ad_active_seed_node) so it works identically in JIT and AOT, and it is
    // NOT masked by pert level: the ep-derivative dimension is independent of
    // the forward perturbation slots and survives any nesting depth (ESH-0117).
    b.SetInsertPoint(lift_bb);
    llvm::Value* node_ptr = tagged_.unpackPtr(operand_tagged);
    llvm::Value* node_val = loadNodeValue(node_ptr);
    llvm::FunctionCallee seed_flag_fn = ctx_.module().getOrInsertFunction(
        "eshkol_ad_seed_flag",
        llvm::FunctionType::get(ctx_.doubleType(), {ctx_.ptrType()}, false));
    llvm::Value* raw_flag = b.CreateCall(seed_flag_fn, {node_ptr});
    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* lifted = packDualToTagged(
        makeDual8(ctx_, node_val, zero, zero, zero, raw_flag, zero, zero, zero));
    llvm::BasicBlock* lift_exit = b.GetInsertBlock(); // packDualToTagged may add blocks
    b.CreateBr(merge_bb);

    b.SetInsertPoint(merge_bb);
    llvm::PHINode* phi = b.CreatePHI(ctx_.taggedValueType(), 3, "jetlift_result");
    phi->addIncoming(operand_tagged, entry_exit);
    phi->addIncoming(operand_tagged, check_exit);
    phi->addIncoming(lifted, lift_exit);
    return phi;
}

/** @brief Extract field 0 (primal value) of a dual-number struct via a temporary alloca + StructGEP load. */
llvm::Value* AutodiffCodegen::getDualPrimal(llvm::Value* dual) {
    if (!dual) return llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // Store dual to temporary alloca
    llvm::Value* dual_ptr = ctx_.builder().CreateAlloca(ctx_.dualNumberType(), nullptr, "temp_dual");
    ctx_.builder().CreateStore(dual, dual_ptr);

    // Extract primal (field 0)
    llvm::Value* primal_ptr = ctx_.builder().CreateStructGEP(ctx_.dualNumberType(), dual_ptr, 0);
    return ctx_.builder().CreateLoad(ctx_.doubleType(), primal_ptr);
}

/** @brief Extract field 1 (e1 tangent) of a dual-number struct via a temporary alloca + StructGEP load. */
llvm::Value* AutodiffCodegen::getDualTangent(llvm::Value* dual) {
    if (!dual) return llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // Store dual to temporary alloca
    llvm::Value* dual_ptr = ctx_.builder().CreateAlloca(ctx_.dualNumberType(), nullptr, "temp_dual");
    ctx_.builder().CreateStore(dual, dual_ptr);

    // Extract tangent (field 1)
    llvm::Value* tangent_ptr = ctx_.builder().CreateStructGEP(ctx_.dualNumberType(), dual_ptr, 1);
    return ctx_.builder().CreateLoad(ctx_.doubleType(), tangent_ptr);
}

/**
 * @brief Heap-allocate an 8-field dual number in the global arena and pack it as a DUAL_NUMBER tagged value.
 *
 * Allocates 64 bytes (eight doubles: value 4-jet + ep-derivative 4-jet,
 * ESH-0117), stores the dual struct, and packs the resulting pointer with
 * type tag ESHKOL_VALUE_DUAL_NUMBER.
 *
 * @param dual the dual-number LLVM struct value to store.
 * @return a tagged pointer value, or a packed null if the global arena / allocator is unavailable.
 */
llvm::Value* AutodiffCodegen::packDualToTagged(llvm::Value* dual) {
    if (!dual) return nullptr;

    llvm::Value* arena_ptr = ctx_.currentArena();

    // Allocate space for dual number on the heap (arena)
    // ESH-0117: use the shared mixed-mode jet layout descriptor. The tag does
    // not carry a width, so this must remain the same size as every native
    // DUAL_NUMBER allocation and as the region evacuator's copy size.
    llvm::Value* size = llvm::ConstantInt::get(
        ctx_.sizeType(), eshkol_ad_payload_size(ESHKOL_AD_PAYLOAD_DUAL_JET));
    llvm::Function* alloc_func = mem_.getArenaAllocate();
    if (!alloc_func) {
        eshkol_warn("packDualToTagged: arena_allocate not found");
        return tagged_.packNull();
    }

    llvm::Value* dual_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr, size});

    // Store dual number to heap-allocated memory
    ctx_.builder().CreateStore(dual, dual_ptr);

    // Pack as pointer type tagged value with DUAL_NUMBER type
    return tagged_.packPtr(dual_ptr, ESHKOL_VALUE_DUAL_NUMBER);
}

/**
 * @brief Unpack a DUAL_NUMBER tagged value's pointer and load the dual struct — the hot straight-line path.
 *
 * Must not introduce basic blocks (callers on this path have already branched
 * on `arg_is_dual` and may set up their own PHIs assuming the builder stays
 * in the same block). Use safeUnpackDualFromTagged when the tagged value may
 * not actually be a dual.
 *
 * @param tagged_val a tagged value already known to carry the DUAL_NUMBER tag.
 * @return the loaded dual-number struct value.
 */
llvm::Value* AutodiffCodegen::unpackDualFromTagged(llvm::Value* tagged_val) {
    if (!tagged_val) return nullptr;

    // Extract pointer from tagged value.  This is the straight-line
    // hot path used by every dual arithmetic site (sin/cos/exp/log/…),
    // which only invokes this after already branching on
    // `arg_is_dual`.  We MUST NOT introduce basic blocks here — many
    // callers immediately set up their own PHIs and assume the builder
    // is still in the same block they were in before this call.
    //
    // For callers that may have a non-dual tagged value (e.g.
    // `derivative()`'s post-call extractor when the lambda body returns
    // a constant), use `safeUnpackDualFromTagged` below, which does the
    // dispatch as separate basic blocks.
    llvm::Value* ptr_val = tagged_.unpackPtr(tagged_val);

    // Load and return dual number
    return ctx_.builder().CreateLoad(ctx_.dualNumberType(), ptr_val);
}

// Safe variant: handles the case where `tagged_val` may not actually be
// a dual.  Returns a dual struct: the original dual if it is one,
// otherwise {primal, 0.0} synthesised from the scalar.
//
// Required for `derivative()` results: the lambda body may return a
// non-dual (constant function, predicate-driven branch with literal
// branches, etc.).  Without this, dereferencing a scalar's data field
// as a heap pointer crashes.
/**
 * @brief Unpack a tagged value as a dual number, synthesizing {primal, 0, 0, 0} (all-zero jet) when it is not one.
 *
 * Required for derivative()/gradient() results: the differentiated lambda
 * body may return a non-dual (constant function, literal branch, etc.), and
 * dereferencing a scalar's data field as a heap pointer would otherwise
 * crash. Branches at runtime on the base type tag; the scalar path converts
 * an int64/bool/char data field via SIToFP or bitcasts a double, per
 * base_type.
 *
 * @param tagged_val a tagged value that may or may not carry the DUAL_NUMBER tag.
 * @return the dual struct (loaded, or synthesized with only the primal field set).
 */
llvm::Value* AutodiffCodegen::adPointToDouble(llvm::Value* tagged_val, const char* what) {
    if (!tagged_val) return llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // Already a raw scalar: nothing is tagged, so nothing can be misread.
    if (tagged_val->getType()->isDoubleTy()) return tagged_val;
    if (tagged_val->getType()->isIntegerTy())
        return ctx_.builder().CreateSIToFP(tagged_val, ctx_.doubleType());
    if (tagged_val->getType() != ctx_.taggedValueType())
        return tagged_.unpackDouble(tagged_val);

    auto& b = ctx_.builder();
    llvm::Function* fn = b.GetInsertBlock()->getParent();

    // Hoist the spill slot: these calls sit inside per-element seeding loops.
    llvm::AllocaInst* slot;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "ad_point_slot");
    }
    b.CreateStore(tagged_val, slot);

    llvm::FunctionCallee coerce = ctx_.module().getOrInsertFunction(
        "eshkol_ad_point_to_double",
        llvm::FunctionType::get(ctx_.doubleType(),
                                {ctx_.ptrType(), ctx_.ptrType()}, false));
    llvm::Value* name = b.CreateGlobalString(what ? what : "autodiff", ".ad_op_name");
    return b.CreateCall(coerce, {slot, name}, "ad_point_dbl");
}

llvm::Value* AutodiffCodegen::adPointPredicate(llvm::Value* tagged_val,
                                               const char* runtime_fn,
                                               bool raw_is_true) {
    auto& b = ctx_.builder();
    // A raw double / raw int is not tagged, so the answer is static.
    if (!tagged_val || tagged_val->getType() != ctx_.taggedValueType())
        return raw_is_true ? llvm::ConstantInt::getTrue(ctx_.context())
                           : llvm::ConstantInt::getFalse(ctx_.context());

    llvm::Function* fn = b.GetInsertBlock()->getParent();
    llvm::AllocaInst* slot;
    {
        llvm::IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "ad_point_probe");
    }
    b.CreateStore(tagged_val, slot);

    llvm::FunctionCallee pred = ctx_.module().getOrInsertFunction(
        runtime_fn, llvm::FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false));
    llvm::Value* r = b.CreateCall(pred, {slot}, "ad_pt_pred");
    return b.CreateICmpNE(r, llvm::ConstantInt::get(ctx_.int32Type(), 0));
}

llvm::Value* AutodiffCodegen::adPointIsScalar(llvm::Value* tagged_val) {
    // A raw double/int reaching here IS a scalar.
    return adPointPredicate(tagged_val, "eshkol_ad_point_is_scalar", /*raw_is_true=*/true);
}

llvm::Value* AutodiffCodegen::adPointIsTaylor(llvm::Value* tagged_val) {
    return adPointPredicate(tagged_val, "eshkol_is_taylor_tagged", /*raw_is_true=*/false);
}

llvm::Value* AutodiffCodegen::adPointIsExactScalar(llvm::Value* tagged_val) {
    // A raw double/int is not a HEAP exact scalar.
    return adPointPredicate(tagged_val, "eshkol_ad_point_is_exact_scalar",
                            /*raw_is_true=*/false);
}

llvm::Value* AutodiffCodegen::adPointIsExactNumber(llvm::Value* tagged_val) {
    // A raw value reaching here is never routed to the exact tier: a raw double
    // is inexact, and a raw integer is packed as an exact tagged int64 by the
    // caller before it asks. Answer false for anything still untagged.
    return adPointPredicate(tagged_val, "eshkol_ad_point_is_exact_number",
                            /*raw_is_true=*/false);
}

llvm::Value* AutodiffCodegen::safeUnpackDualFromTagged(llvm::Value* tagged_val) {
    if (!tagged_val) return nullptr;

    llvm::Value* type_tag = tagged_.getType(tagged_val);
    llvm::Value* base_type = tagged_.getBaseType(type_tag);
    llvm::Value* is_dual = ctx_.builder().CreateICmpEQ(base_type,
        llvm::ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));

    llvm::Function* func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* dual_path = llvm::BasicBlock::Create(ctx_.context(), "sudft_dual", func);
    llvm::BasicBlock* scalar_path = llvm::BasicBlock::Create(ctx_.context(), "sudft_scalar", func);
    llvm::BasicBlock* merge_bb = llvm::BasicBlock::Create(ctx_.context(), "sudft_merge", func);

    ctx_.builder().CreateCondBr(is_dual, dual_path, scalar_path);

    // Dual path: load the heap-allocated dual struct.
    ctx_.builder().SetInsertPoint(dual_path);
    llvm::Value* dual_ptr = tagged_.unpackPtr(tagged_val);
    llvm::Value* loaded_dual = ctx_.builder().CreateLoad(ctx_.dualNumberType(), dual_ptr, "sudft_loaded");
    llvm::BasicBlock* dual_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(merge_bb);

    // Scalar path: extract a primal double, build {primal, 0.0}.
    //
    // ESH-0393: this used to pick between a bitcast (DOUBLE) and SIToFP
    // ("everything else with a numeric data field — INT64, BOOL, CHAR"). That
    // enumeration silently assumed a heap pointer never arrives here, but an
    // EXACT rational or bignum point is HEAP-tagged, so its data field IS a
    // pointer — and `(derivative (lambda (x) (* x x)) 1/3)` differentiated at
    // the rational object's ADDRESS, returning a number of heap magnitude.
    // Classify by the runtime tag instead (adPointToDouble), which converts
    // every numeric representation to the double it denotes and refuses a
    // genuinely non-numeric point rather than fabricating one.
    ctx_.builder().SetInsertPoint(scalar_path);
    llvm::Value* primal_final = adPointToDouble(tagged_val, "derivative");
    // ESH-0117: start from a fully-zeroed 8-field dual so the e2/e1e2 and the
    // ep-derivative 4-jet (fields 4-7) are 0; only the primal is filled.
    llvm::Value* synth_dual = llvm::ConstantAggregateZero::get(ctx_.dualNumberType());
    synth_dual = ctx_.builder().CreateInsertValue(synth_dual, primal_final, {0});
    llvm::BasicBlock* scalar_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(merge_bb);

    ctx_.builder().SetInsertPoint(merge_bb);
    llvm::PHINode* phi = ctx_.builder().CreatePHI(ctx_.dualNumberType(), 2, "sudft_result");
    phi->addIncoming(loaded_dual, dual_exit);
    phi->addIncoming(synth_dual, scalar_exit);
    return phi;
}

// Dual arithmetic (4-component jets). Each is the exact truncated-Taylor
// rule for v = f0 + f1 e1 + f2 e2 + f3 e1e2.

// (a + b): componentwise over all 8 jet components (value 4-jet + ep-deriv).
/** @brief Dual addition (a + b): componentwise FAdd over all 8 jet fields (value 4-jet + ep-derivative 4-jet). */
llvm::Value* AutodiffCodegen::dualAdd(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* r[8];
    for (unsigned i = 0; i < 8; ++i)
        r[i] = b.CreateFAdd(dualField(ctx_, dual_a, i), dualField(ctx_, dual_b, i));
    return makeDual8(ctx_, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

// (a - b): componentwise over all 8 jet components.
/** @brief Dual subtraction (a - b): componentwise FSub over all 8 jet fields. */
llvm::Value* AutodiffCodegen::dualSub(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* r[8];
    for (unsigned i = 0; i < 8; ++i)
        r[i] = b.CreateFSub(dualField(ctx_, dual_a, i), dualField(ctx_, dual_b, i));
    return makeDual8(ctx_, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

// (a * b): bilinear product rule, keeping the mixed e1e2 cross term.
//   r0 = a0 b0
//   r1 = a1 b0 + a0 b1
//   r2 = a2 b0 + a0 b2
//   r3 = a3 b0 + a1 b2 + a2 b1 + a0 b3
/**
 * @brief Dual multiplication (a * b): bilinear product rule over the value 4-jet, plus the ESH-0117 ep-derivative chain rule d/dep(a*b) = a'⊗b + a⊗b'.
 *
 * Uses jet4Mul to compute the exact bilinear product (keeping the mixed
 * e1e2 cross term) for both the value 4-jet and the ep-derivative 4-jet.
 *
 * @param dual_a left operand jet.
 * @param dual_b right operand jet.
 * @return the product jet, or nullptr if either operand is null.
 */
llvm::Value* AutodiffCodegen::dualMul(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;
    auto& b = ctx_.builder();
    // value 4-jets
    llvm::Value* a0 = dualField(ctx_, dual_a, 0), *a1 = dualField(ctx_, dual_a, 1),
                *a2 = dualField(ctx_, dual_a, 2), *a3 = dualField(ctx_, dual_a, 3);
    llvm::Value* b0 = dualField(ctx_, dual_b, 0), *b1 = dualField(ctx_, dual_b, 1),
                *b2 = dualField(ctx_, dual_b, 2), *b3 = dualField(ctx_, dual_b, 3);
    // ep-derivative 4-jets
    llvm::Value* ap0 = dualField(ctx_, dual_a, 4), *ap1 = dualField(ctx_, dual_a, 5),
                *ap2 = dualField(ctx_, dual_a, 6), *ap3 = dualField(ctx_, dual_a, 7);
    llvm::Value* bp0 = dualField(ctx_, dual_b, 4), *bp1 = dualField(ctx_, dual_b, 5),
                *bp2 = dualField(ctx_, dual_b, 6), *bp3 = dualField(ctx_, dual_b, 7);
    // value = a ⊗ b
    std::array<llvm::Value*, 4> v = jet4Mul(ctx_, a0, a1, a2, a3, b0, b1, b2, b3, false, false);
    // ESH-0117: d/dep (a·b) = a' ⊗ b + a ⊗ b'  (both 4-jet products)
    std::array<llvm::Value*, 4> t1 = jet4Mul(ctx_, ap0, ap1, ap2, ap3, b0, b1, b2, b3, true, false);
    std::array<llvm::Value*, 4> t2 = jet4Mul(ctx_, a0, a1, a2, a3, bp0, bp1, bp2, bp3, false, true);
    llvm::Value* p[4];
    for (int i = 0; i < 4; ++i) p[i] = b.CreateFAdd(t1[i], t2[i]);
    return makeDual8(ctx_, v[0], v[1], v[2], v[3], p[0], p[1], p[2], p[3]);
}

// (a / b) by the division recurrence over the jet, the same recurrence the
// Taylor kernel's tr_div runs over a series (SW-222):
//     q_S = (a_S - sum_{T nonempty, T subset of S} b_T q_{S\T}) / b_0,
// with S running over the monomials 1, e1, e2, e1e2 in order, and the
// ep-derivative jet q' = (a' - q b') / b by the same recurrence. A zero
// perturbation coefficient of b contributes nothing (pertMul), so at a simple
// pole the jet is the closed form's: d/dx (1/x) at 0 is -inf, where the
// former a * (1/b) chain multiplied an infinite g'(0) by a zero coefficient
// and answered NaN. At a pole of higher order than the seed the recurrence
// ends in 0/0 and stays NaN; it never invents a finite value.
/**
 * @brief Dual division (a / b) by the jet division recurrence.
 *
 * @param dual_a numerator jet.
 * @param dual_b denominator jet.
 * @return the quotient jet, or nullptr if either operand is null.
 */
llvm::Value* AutodiffCodegen::dualDiv(llvm::Value* dual_a, llvm::Value* dual_b) {
    if (!dual_a || !dual_b) return nullptr;
    auto& bld = ctx_.builder();
    llvm::Value* a[8];
    llvm::Value* bv[8];
    for (unsigned i = 0; i < 8; ++i) {
        a[i] = dualField(ctx_, dual_a, i);
        bv[i] = dualField(ctx_, dual_b, i);
    }
    // n[0..3] / d[0..3], where n0 is a perturbation coefficient when
    // `n0_pert` (an ep-derivative jet) and a primal otherwise.
    auto div4 = [&](llvm::Value* const* n, llvm::Value* const* d, bool n0_pert) {
        std::array<llvm::Value*, 4> q;
        auto m = [&](llvm::Value* x, llvm::Value* y, bool y_pert) {
            return pertMul(ctx_, x, true, y, y_pert);
        };
        q[0] = bld.CreateFDiv(n[0], d[0]);
        q[1] = bld.CreateFDiv(bld.CreateFSub(n[1], m(d[1], q[0], n0_pert)), d[0]);
        q[2] = bld.CreateFDiv(bld.CreateFSub(n[2], m(d[2], q[0], n0_pert)), d[0]);
        llvm::Value* sum = bld.CreateFAdd(bld.CreateFAdd(m(d[1], q[2], true), m(d[2], q[1], true)),
                                          m(d[3], q[0], n0_pert));
        q[3] = bld.CreateFDiv(bld.CreateFSub(n[3], sum), d[0]);
        return q;
    };
    std::array<llvm::Value*, 4> q = div4(a, bv, false);
    // q' = (a' - q b') / b
    std::array<llvm::Value*, 4> qb = jet4Mul(ctx_, q[0], q[1], q[2], q[3],
                                             bv[4], bv[5], bv[6], bv[7], false, true);
    llvm::Value* num[4];
    for (int i = 0; i < 4; ++i) num[i] = bld.CreateFSub(a[4 + i], qb[i]);
    std::array<llvm::Value*, 4> p = div4(num, bv, true);
    return makeDual8(ctx_, q[0], q[1], q[2], q[3], p[0], p[1], p[2], p[3]);
}

// ===== DUAL NUMBER MATH OPERATIONS =====
// These implement chain rule for various math functions

// Helper: Get or declare math function
/**
 * @brief Get or declare the libm scalar math function `name` (double args and
 *        return; pow/atan2 take two doubles).
 *
 * Three properties this function must have, each of which it once lacked:
 *
 *  1. It NEVER returns null. A cached row was returned verbatim, so a null row
 *     — see EshkolLLVMCodeGen::mathFunc for how `function_table[name]` inserts
 *     one — propagated into IRBuilder::CreateCall and killed the compiler.
 *  2. It never binds to a same-named function of a DIFFERENT type. A module
 *     symbol is not a namespace: `@exp` may be a user program's
 *     `(define (exp x) ...)` under the tagged-value ABI, and calling that with
 *     `double` arguments is a miscompile. libm_codegen::unary/binary answer
 *     with the namespaced LLVM intrinsic wherever one exists.
 *  3. What it hands back is RECORDED in function_table_. The old code returned
 *     a module symbol it found by name without registering it, which left the
 *     shared table without a row for `exp` — the state that turned
 *     `(elu t 2)` followed by `(exp -2.0)` into a compile-time SIGSEGV.
 *
 * @param name libm function name (e.g. "sin", "pow").
 * @return the declared/found LLVM function; never null.
 */
llvm::Function* AutodiffCodegen::getMathFunc(const std::string& name) {
    const bool is_binary = (name == "pow" || name == "atan2");
    std::vector<llvm::Type*> args(is_binary ? 2u : 1u, ctx_.doubleType());
    llvm::FunctionType* wanted = llvm::FunctionType::get(ctx_.doubleType(), args, false);

    // A cached row is only usable when it is non-null AND has the signature
    // this call is about to emit.
    if (function_table_) {
        auto it = function_table_->find(name);
        if (it != function_table_->end() && it->second &&
            it->second->getFunctionType() == wanted) {
            return it->second;
        }
    }

    llvm::Function* func = is_binary
        ? libm_codegen::binary(ctx_.module(), name, ctx_.doubleType())
        : libm_codegen::unary(ctx_.module(), name, ctx_.doubleType());

    if (function_table_ && func) {
        (*function_table_)[name] = func;
    }

    return func;
}

// Unary dual math: each computes the scalar function value g(a), first
// derivative g'(a) and second derivative g''(a) at the primal a, then defers
// to dualUnaryChain which propagates both perturbation slots + the mixed
// second-order term exactly. (a = primal = field 0.)

/** @brief Dual sin: g=sin, g'=cos, g''=-sin, g'''=-cos, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualSin(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* sin_func = getMathFunc("sin");
    llvm::Function* cos_func = getMathFunc("cos");
    if (!sin_func || !cos_func) return nullptr;
    llvm::Value* sa = ctx_.builder().CreateCall(sin_func, {a});
    llvm::Value* ca = ctx_.builder().CreateCall(cos_func, {a});
    // g=sin, g'=cos, g''=-sin, g'''=-cos
    return dualUnaryChain(ctx_, dual, sa, ca, ctx_.builder().CreateFNeg(sa),
                          ctx_.builder().CreateFNeg(ca));
}

/** @brief Dual cos: g=cos, g'=-sin, g''=-cos, g'''=sin, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualCos(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* sin_func = getMathFunc("sin");
    llvm::Function* cos_func = getMathFunc("cos");
    if (!sin_func || !cos_func) return nullptr;
    llvm::Value* sa = ctx_.builder().CreateCall(sin_func, {a});
    llvm::Value* ca = ctx_.builder().CreateCall(cos_func, {a});
    // g=cos, g'=-sin, g''=-cos, g'''=sin
    return dualUnaryChain(ctx_, dual, ca, ctx_.builder().CreateFNeg(sa),
                          ctx_.builder().CreateFNeg(ca), sa);
}

/** @brief Dual exp: g=g'=g''=g'''=exp(a), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualExp(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* exp_func = getMathFunc("exp");
    if (!exp_func) return nullptr;
    llvm::Value* ea = ctx_.builder().CreateCall(exp_func, {a});
    // g=g'=g''=g'''=exp(a)
    return dualUnaryChain(ctx_, dual, ea, ea, ea, ea);
}

/** @brief Dual natural log: g=log(a), g'=1/a, g''=-1/a^2, g'''=2/a^3, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualLog(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* log_func = getMathFunc("log");
    if (!log_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* la = b.CreateCall(log_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* fpa = b.CreateFDiv(one, a);                 // 1/a
    llvm::Value* fppa = b.CreateFNeg(b.CreateFMul(fpa, fpa)); // -1/a^2
    // g'''=2/a^3 for the ESH-0117 ep-derivative triple term.
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* fpppa = b.CreateFMul(two, b.CreateFMul(fpa, b.CreateFMul(fpa, fpa)));
    return dualUnaryChain(ctx_, dual, la, fpa, fppa, fpppa);
}

/** @brief Dual tan: g=tan(a), g'=sec^2(a)=1+tan^2(a), g''=2 tan(a) sec^2(a), propagated via dualUnaryChain (no third-derivative term supplied). */
llvm::Value* AutodiffCodegen::dualTan(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* tan_func = getMathFunc("tan");
    if (!tan_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* ta = b.CreateCall(tan_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* sec2 = b.CreateFAdd(one, b.CreateFMul(ta, ta));  // 1+tan^2 = sec^2
    // g'=sec^2, g''=2 tan sec^2
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
    llvm::Value* fppa = b.CreateFMul(two, b.CreateFMul(ta, sec2));
    // g''' = 2 sec^2 (1 + 3 tan^2)
    llvm::Value* fpppa = b.CreateFMul(
        b.CreateFMul(two, sec2),
        b.CreateFAdd(one, b.CreateFMul(three, b.CreateFMul(ta, ta))));
    return dualUnaryChain(ctx_, dual, ta, sec2, fppa, fpppa);
}

/** @brief Dual sqrt: g=sqrt(a), g'=1/(2 sqrt(a)), g''=-1/(4 a sqrt(a)), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualSqrt(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* sqrt_func = getMathFunc("sqrt");
    if (!sqrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* s = b.CreateCall(sqrt_func, {a});
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* four = llvm::ConstantFP::get(ctx_.doubleType(), 4.0);
    llvm::Value* fpa = b.CreateFDiv(llvm::ConstantFP::get(ctx_.doubleType(), 1.0),
                                    b.CreateFMul(two, s));            // 1/(2*sqrt)
    // g'' = -1/(4 a^{3/2}) = -1/(4*a*sqrt), g''' = 3/(8 a^{5/2}) = 3/(8*a^2*sqrt)
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(
        llvm::ConstantFP::get(ctx_.doubleType(), 1.0),
        b.CreateFMul(four, b.CreateFMul(a, s))));
    llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
    llvm::Value* eight = llvm::ConstantFP::get(ctx_.doubleType(), 8.0);
    llvm::Value* fpppa = b.CreateFDiv(
        three, b.CreateFMul(eight, b.CreateFMul(b.CreateFMul(a, a), s)));
    return dualUnaryChain(ctx_, dual, s, fpa, fppa, fpppa);
}

// Power. (a^b). For a CONSTANT exponent (the common (pow x n) case) this is a
// unary jet of g(x)=x^b with g'=b x^{b-1}, g''=b(b-1) x^{b-2} — exact and
// valid for negative base. For a non-constant (dual) exponent we compose
// exp(b*log(a)) over the 4-component jets (exact for a>0; matches the prior
// behaviour, which already required log(a)).
/**
 * @brief Dual power (a^b), dispatching per-component between an exact constant-exponent jet and a general dual-exponent jet.
 *
 * For a runtime-detected constant exponent (e1/e2/e1e2 slots of the exponent
 * all zero — the common (pow x n) case) computes the unary jet of
 * g(x)=x^b directly (g'=b x^{b-1}, g''=b(b-1) x^{b-2}, g'''=b(b-1)(b-2) x^{b-3}),
 * exact and valid for negative base. For a genuinely dual exponent, composes
 * exp(b*log(a)) over the 4-component jets (valid for a>0), then patches the
 * primal back to pow(a,b) for negative-base parity. A runtime select blends
 * the two per jet component according to the constant-exponent test.
 *
 * @param dual_base base jet.
 * @param dual_exp exponent jet.
 * @return the power jet, or nullptr if either operand is null.
 */
llvm::Value* AutodiffCodegen::dualPow(llvm::Value* dual_base, llvm::Value* dual_exp) {
    if (!dual_base || !dual_exp) return nullptr;
    auto& bld = ctx_.builder();
    llvm::Function* pow_func = getMathFunc("pow");
    if (!pow_func) return nullptr;

    llvm::Value* a = dualField(ctx_, dual_base, 0);
    llvm::Value* bexp = dualField(ctx_, dual_exp, 0);

    // Detect a constant exponent at runtime: e1/e2/e1e2 slots all zero.
    llvm::Value* e1 = dualField(ctx_, dual_exp, 1);
    llvm::Value* e2 = dualField(ctx_, dual_exp, 2);
    llvm::Value* e12 = dualField(ctx_, dual_exp, 3);
    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);

    // --- constant-exponent jet (exact, negative-base safe) ---
    llvm::Value* value = bld.CreateCall(pow_func, {a, bexp});      // a^b
    llvm::Value* bm1 = bld.CreateFSub(bexp, one);
    llvm::Value* bm2 = bld.CreateFSub(bexp, llvm::ConstantFP::get(ctx_.doubleType(), 2.0));
    llvm::Value* bm3 = bld.CreateFSub(bexp, llvm::ConstantFP::get(ctx_.doubleType(), 3.0));
    // A vanishing falling-factorial coefficient means this derivative is
    // identically zero. Do not let 0 * pow(0, negative) manufacture NaN for
    // x^0, x^1, or the third derivative of x^2 at the origin.
    auto power_derivative = [&](llvm::Value* coefficient, llvm::Value* exponent) {
        if (auto* constant = llvm::dyn_cast<llvm::ConstantFP>(coefficient))
            if (constant->isZero()) return zero;
        llvm::Value* product = bld.CreateFMul(coefficient,
                                             bld.CreateCall(pow_func, {a, exponent}));
        return bld.CreateSelect(bld.CreateFCmpOEQ(coefficient, zero), zero, product);
    };
    llvm::Value* gpa = power_derivative(bexp, bm1);
    llvm::Value* gppa = power_derivative(bld.CreateFMul(bexp, bm1), bm2);
    // g'''=b(b-1)(b-2) a^{b-3} for the ESH-0117 ep-derivative triple term.
    llvm::Value* gpppa = power_derivative(
        bld.CreateFMul(bld.CreateFMul(bexp, bm1), bm2), bm3);
    llvm::Value* const_jet = dualUnaryChain(ctx_, dual_base, value, gpa, gppa, gpppa);

    // --- general dual-exponent jet: exp(b * log(a)) ---
    llvm::Value* log_base = dualLog(dual_base);          // 4-comp log
    llvm::Value* t = dualMul(dual_exp, log_base);        // b*log(a)
    llvm::Value* gen_jet = dualExp(t);                   // exp(...) = a^b (a>0)
    // Replace its primal with pow(a,b) for negative-base parity with prior code.
    gen_jet = bld.CreateInsertValue(gen_jet, value, {0});

    // Select per-component between the constant- and general-exponent jets.
    llvm::Value* exp_is_const =
        bld.CreateAnd(bld.CreateAnd(bld.CreateFCmpOEQ(e1, zero), bld.CreateFCmpOEQ(e2, zero)),
                      bld.CreateFCmpOEQ(e12, zero));
    for (unsigned i = 4; i < 8; ++i)
        exp_is_const = bld.CreateAnd(exp_is_const,
            bld.CreateFCmpOEQ(dualField(ctx_, dual_exp, i), zero));
    llvm::Value* r[8];
    for (unsigned i = 0; i < 8; ++i)
        r[i] = bld.CreateSelect(exp_is_const, dualField(ctx_, const_jet, i),
                                dualField(ctx_, gen_jet, i));
    return makeDual8(ctx_, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

/** @brief Dual asin: g=asin(a), g'=1/sqrt(1-a^2), g''=a/(1-a^2)^{3/2}, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAsin(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* asin_func = getMathFunc("asin");
    llvm::Function* sqrt_func = getMathFunc("sqrt");
    if (!asin_func || !sqrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(asin_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* t = b.CreateFSub(one, b.CreateFMul(a, a));      // 1-a^2
    llvm::Value* r = b.CreateCall(sqrt_func, {t});
    llvm::Value* fpa = b.CreateFDiv(one, r);                     // 1/sqrt(1-a^2)
    llvm::Value* fppa = b.CreateFDiv(a, b.CreateFMul(t, r));     // a/(1-a^2)^{3/2}
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* fpppa = b.CreateFDiv(
        b.CreateFAdd(one, b.CreateFMul(two, b.CreateFMul(a, a))),
        b.CreateFMul(b.CreateFMul(t, t), r));                    // (1+2a^2)/(1-a^2)^{5/2}
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual acos: g=acos(a), g'=-1/sqrt(1-a^2), g''=-a/(1-a^2)^{3/2}, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAcos(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* acos_func = getMathFunc("acos");
    llvm::Function* sqrt_func = getMathFunc("sqrt");
    if (!acos_func || !sqrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(acos_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* t = b.CreateFSub(one, b.CreateFMul(a, a));
    llvm::Value* r = b.CreateCall(sqrt_func, {t});
    llvm::Value* fpa = b.CreateFNeg(b.CreateFDiv(one, r));       // -1/sqrt(1-a^2)
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(a, b.CreateFMul(t, r))); // -a/(1-a^2)^{3/2}
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* fpppa = b.CreateFNeg(b.CreateFDiv(
        b.CreateFAdd(one, b.CreateFMul(two, b.CreateFMul(a, a))),
        b.CreateFMul(b.CreateFMul(t, t), r)));                   // -(1+2a^2)/(1-a^2)^{5/2}
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual atan: g=atan(a), g'=1/(1+a^2), g''=-2a/(1+a^2)^2, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAtan(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* atan_func = getMathFunc("atan");
    if (!atan_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(atan_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* u = b.CreateFAdd(one, b.CreateFMul(a, a));      // 1+a^2
    llvm::Value* fpa = b.CreateFDiv(one, u);
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* six = llvm::ConstantFP::get(ctx_.doubleType(), 6.0);
    llvm::Value* u2 = b.CreateFMul(u, u);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(b.CreateFMul(two, a), u2));  // -2a/(1+a^2)^2
    llvm::Value* fpppa = b.CreateFDiv(
        b.CreateFSub(b.CreateFMul(six, b.CreateFMul(a, a)), two),
        b.CreateFMul(u2, u));                                                  // (6a^2-2)/(1+a^2)^3
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual abs: g=|a|, g'=sign(a) (0 at a=0), g''=0, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAbs(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* fabs_func = getMathFunc("fabs");
    if (!fabs_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* abs_a = b.CreateCall(fabs_func, {a});
    llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
    llvm::Value* is_zero = b.CreateFCmpOEQ(a, zero);
    llvm::Value* sign = b.CreateSelect(is_zero, zero, b.CreateFDiv(a, abs_a));
    // g'=sign, g''=0 (a.e.)
    return dualUnaryChain(ctx_, dual, abs_a, sign, zero);
}

/** @brief Dual negation (-a): componentwise FNeg over all 8 jet fields. */
llvm::Value* AutodiffCodegen::dualNeg(llvm::Value* dual) {
    if (!dual) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* r[8];
    for (unsigned i = 0; i < 8; ++i) r[i] = b.CreateFNeg(dualField(ctx_, dual, i));
    return makeDual8(ctx_, r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]);
}

/** @brief Dual sinh: g=sinh(a), g'=cosh(a), g''=sinh(a), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualSinh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* sinh_func = getMathFunc("sinh");
    llvm::Function* cosh_func = getMathFunc("cosh");
    if (!sinh_func || !cosh_func) return nullptr;
    llvm::Value* sa = ctx_.builder().CreateCall(sinh_func, {a});
    llvm::Value* ca = ctx_.builder().CreateCall(cosh_func, {a});
    // g=sinh, g'=cosh, g''=sinh, g'''=cosh
    return dualUnaryChain(ctx_, dual, sa, ca, sa, ca);
}

/** @brief Dual cosh: g=cosh(a), g'=sinh(a), g''=cosh(a), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualCosh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* sinh_func = getMathFunc("sinh");
    llvm::Function* cosh_func = getMathFunc("cosh");
    if (!sinh_func || !cosh_func) return nullptr;
    llvm::Value* sa = ctx_.builder().CreateCall(sinh_func, {a});
    llvm::Value* ca = ctx_.builder().CreateCall(cosh_func, {a});
    // g=cosh, g'=sinh, g''=cosh, g'''=sinh
    return dualUnaryChain(ctx_, dual, ca, sa, ca, sa);
}

/** @brief Dual tanh: g=tanh(a), g'=1-tanh^2(a) (sech^2), g''=-2 tanh(a) sech^2(a), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualTanh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* tanh_func = getMathFunc("tanh");
    if (!tanh_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* ta = b.CreateCall(tanh_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* sech2 = b.CreateFSub(one, b.CreateFMul(ta, ta));  // 1-tanh^2
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFMul(two, b.CreateFMul(ta, sech2))); // -2 tanh sech^2
    // g''' = 2 sech^2 (3 tanh^2 - 1)
    llvm::Value* fpppa = b.CreateFMul(
        b.CreateFMul(two, sech2),
        b.CreateFSub(b.CreateFMul(three, b.CreateFMul(ta, ta)), one));
    return dualUnaryChain(ctx_, dual, ta, sech2, fppa, fpppa);
}

/** @brief Dual asinh: g=asinh(a), g'=1/sqrt(a^2+1), g''=-a/(a^2+1)^{3/2}, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAsinh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* asinh_func = getMathFunc("asinh");
    llvm::Function* sqrt_func = getMathFunc("sqrt");
    if (!asinh_func || !sqrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(asinh_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* u = b.CreateFAdd(one, b.CreateFMul(a, a));    // a^2+1
    llvm::Value* r = b.CreateCall(sqrt_func, {u});
    llvm::Value* fpa = b.CreateFDiv(one, r);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(a, b.CreateFMul(u, r))); // -a/(a^2+1)^{3/2}
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* fpppa = b.CreateFDiv(
        b.CreateFSub(b.CreateFMul(two, b.CreateFMul(a, a)), one),
        b.CreateFMul(b.CreateFMul(u, u), r));                              // (2a^2-1)/(a^2+1)^{5/2}
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual acosh: g=acosh(a), g'=1/sqrt(a^2-1), g''=-a/(a^2-1)^{3/2}, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAcosh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* acosh_func = getMathFunc("acosh");
    llvm::Function* sqrt_func = getMathFunc("sqrt");
    if (!acosh_func || !sqrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(acosh_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* u = b.CreateFSub(b.CreateFMul(a, a), one);    // a^2-1
    llvm::Value* r = b.CreateCall(sqrt_func, {u});
    llvm::Value* fpa = b.CreateFDiv(one, r);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(a, b.CreateFMul(u, r))); // -a/(a^2-1)^{3/2}
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* fpppa = b.CreateFDiv(
        b.CreateFAdd(b.CreateFMul(two, b.CreateFMul(a, a)), one),
        b.CreateFMul(b.CreateFMul(u, u), r));                              // (2a^2+1)/(a^2-1)^{5/2}
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual atanh: g=atanh(a), g'=1/(1-a^2), g''=2a/(1-a^2)^2, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualAtanh(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* atanh_func = getMathFunc("atanh");
    if (!atanh_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(atanh_func, {a});
    llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
    llvm::Value* u = b.CreateFSub(one, b.CreateFMul(a, a));    // 1-a^2
    llvm::Value* fpa = b.CreateFDiv(one, u);
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* six = llvm::ConstantFP::get(ctx_.doubleType(), 6.0);
    llvm::Value* u2 = b.CreateFMul(u, u);
    llvm::Value* fppa = b.CreateFDiv(b.CreateFMul(two, a), u2); // 2a/(1-a^2)^2
    llvm::Value* fpppa = b.CreateFDiv(
        b.CreateFAdd(two, b.CreateFMul(six, b.CreateFMul(a, a))),
        b.CreateFMul(u2, u));                                   // (2+6a^2)/(1-a^2)^3
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual log10: g=log10(a), g'=1/(a ln10), g''=-1/(a^2 ln10), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualLog10(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* log10_func = getMathFunc("log10");
    if (!log10_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(log10_func, {a});
    llvm::Value* ln10 = llvm::ConstantFP::get(ctx_.doubleType(), 2.302585092994046);
    llvm::Value* ac = b.CreateFMul(a, ln10);
    llvm::Value* fpa = b.CreateFDiv(llvm::ConstantFP::get(ctx_.doubleType(), 1.0), ac); // 1/(a ln10)
    llvm::Value* a2 = b.CreateFMul(a, a);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(
        llvm::ConstantFP::get(ctx_.doubleType(), 1.0), b.CreateFMul(a2, ln10))); // -1/(a^2 ln10)
    llvm::Value* fpppa = b.CreateFDiv(
        llvm::ConstantFP::get(ctx_.doubleType(), 2.0), b.CreateFMul(b.CreateFMul(a2, a), ln10)); // 2/(a^3 ln10)
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual log2: g=log2(a), g'=1/(a ln2), g''=-1/(a^2 ln2), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualLog2(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* log2_func = getMathFunc("log2");
    if (!log2_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(log2_func, {a});
    llvm::Value* ln2 = llvm::ConstantFP::get(ctx_.doubleType(), 0.6931471805599453);
    llvm::Value* ac = b.CreateFMul(a, ln2);
    llvm::Value* fpa = b.CreateFDiv(llvm::ConstantFP::get(ctx_.doubleType(), 1.0), ac);
    llvm::Value* a2 = b.CreateFMul(a, a);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(
        llvm::ConstantFP::get(ctx_.doubleType(), 1.0), b.CreateFMul(a2, ln2)));
    llvm::Value* fpppa = b.CreateFDiv(
        llvm::ConstantFP::get(ctx_.doubleType(), 2.0), b.CreateFMul(b.CreateFMul(a2, a), ln2));
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual exp2: g=2^a, g'=2^a ln2, g''=2^a ln2^2, propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualExp2(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* exp2_func = getMathFunc("exp2");
    if (!exp2_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* va = b.CreateCall(exp2_func, {a});               // 2^a
    llvm::Value* ln2 = llvm::ConstantFP::get(ctx_.doubleType(), 0.6931471805599453);
    llvm::Value* fpa = b.CreateFMul(va, ln2);                     // 2^a ln2
    llvm::Value* fppa = b.CreateFMul(fpa, ln2);                   // 2^a ln2^2
    llvm::Value* fpppa = b.CreateFMul(fppa, ln2);                 // 2^a ln2^3
    return dualUnaryChain(ctx_, dual, va, fpa, fppa, fpppa);
}

/** @brief Dual cbrt: g=a^{1/3}, g'=1/(3 a^{2/3}), g''=-2/(9 a^{5/3}), propagated via dualUnaryChain. */
llvm::Value* AutodiffCodegen::dualCbrt(llvm::Value* dual) {
    if (!dual) return nullptr;
    llvm::Value* a = dualField(ctx_, dual, 0);
    llvm::Function* cbrt_func = getMathFunc("cbrt");
    if (!cbrt_func) return nullptr;
    auto& b = ctx_.builder();
    llvm::Value* c = b.CreateCall(cbrt_func, {a});               // a^{1/3}
    llvm::Value* c2 = b.CreateFMul(c, c);
    llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
    llvm::Value* fpa = b.CreateFDiv(llvm::ConstantFP::get(ctx_.doubleType(), 1.0),
                                    b.CreateFMul(three, c2));      // 1/(3 a^{2/3})
    // g'' = -2/9 a^{-5/3} = -2/(9 c^5), g''' = 10/27 a^{-8/3} = 10/(27 c^8)
    llvm::Value* c5 = b.CreateFMul(b.CreateFMul(c2, c2), c);
    llvm::Value* c8 = b.CreateFMul(c5, b.CreateFMul(c2, c));
    llvm::Value* nine = llvm::ConstantFP::get(ctx_.doubleType(), 9.0);
    llvm::Value* two = llvm::ConstantFP::get(ctx_.doubleType(), 2.0);
    llvm::Value* ten = llvm::ConstantFP::get(ctx_.doubleType(), 10.0);
    llvm::Value* twenty_seven = llvm::ConstantFP::get(ctx_.doubleType(), 27.0);
    llvm::Value* fppa = b.CreateFNeg(b.CreateFDiv(two, b.CreateFMul(nine, c5)));
    llvm::Value* fpppa = b.CreateFDiv(ten, b.CreateFMul(twenty_seven, c8));
    return dualUnaryChain(ctx_, dual, c, fpa, fppa, fpppa);
}

// Helper to get arena pointer from global
/** @brief Load the current value of the `__global_arena` global, or nullptr if the global does not exist. */
llvm::Value* AutodiffCodegen::getArenaPtr() {
    llvm::Value* current_arena = ctx_.currentArena();
    llvm::FunctionCallee home = ctx_.module().getOrInsertFunction(
        "eshkol_ad_home_arena",
        llvm::FunctionType::get(ctx_.ptrType(), {ctx_.ptrType()}, false));
    return ctx_.builder().CreateCall(home, {current_arena}, "ad_home_arena");
}

/** @brief Emit `eshkol_ad_node_probe(arena, bits, expect_type)`: is this element
 *         bit pattern a LIVE tape node, decided by arena residency before any
 *         load through it?
 *
 * A tensor element slot holds either an f64 bit pattern or a tape-node pointer,
 * and the ranges overlap — every subnormal double has a zero exponent field and
 * a bit pattern below the pointer ceiling. The range tests here are only a cheap
 * pre-filter; this probe is what actually decides, and it never dereferences a
 * candidate the arena does not own. Pass -1 for @p expect_type to accept any
 * plausible node tag. Returns an i1. */
llvm::Value* AutodiffCodegen::emitAdNodeProbe(llvm::Value* elem_bits, int32_t expect_type) {
    auto& b = ctx_.builder();
    llvm::Function* fn = ctx_.module().getFunction("eshkol_ad_node_probe");
    if (!fn) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.int32Type(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.int32Type()}, false);
        fn = llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                    "eshkol_ad_node_probe", &ctx_.module());
    }
    /* Pass the caller's current arena unchanged.  getArenaPtr() deliberately
     * remaps allocations to the tape home arena; using it here would make the
     * runtime probe's fallback check a no-op whenever the tape home differs
     * from the current allocation domain, causing live element nodes to look
     * like constants.  eshkol_ad_node_probe performs the home/current dual
     * residency check itself. */
    llvm::Value* arena_ptr = ctx_.currentArena();
    if (!arena_ptr) arena_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
    llvm::Value* r = b.CreateCall(fn, {arena_ptr, elem_bits,
        llvm::ConstantInt::get(ctx_.int32Type(), expect_type)}, "ad_node_probe");
    return b.CreateICmpNE(r, llvm::ConstantInt::get(ctx_.int32Type(), 0));
}

// Create AD node for a constant value (gradient = 0)
/**
 * @brief Allocate a reverse-mode AD tape node of type AD_NODE_CONSTANT (gradient fixed at 0).
 *
 * Converts an integer value to double if needed, allocates the node via the
 * arena's AD-node-with-header allocator, zero-initializes its gradient and
 * input pointers, assigns it a fresh node id, and — if a current AD tape is
 * live — appends it to the tape.
 *
 * @param value the constant's value (double, or integer to be converted).
 * @return pointer to the newly allocated AD node, or nullptr on failure.
 */
llvm::Value* AutodiffCodegen::createADConstant(llvm::Value* value) {
    if (!value) return nullptr;

    // Convert value to double if needed
    if (value->getType()->isIntegerTy()) {
        value = ctx_.builder().CreateSIToFP(value, ctx_.doubleType());
    }

    // Allocate AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    llvm::StructType* ad_type = ctx_.adNodeType();

    // Set type = AD_NODE_CONSTANT (0)
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), 0), type_ptr);

    // Set value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(value, value_ptr);

    // Initialize gradient = 0.0
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(llvm::ConstantFP::get(ctx_.doubleType(), 0.0), grad_ptr);

    // Set input pointers to null
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    ctx_.builder().CreateStore(llvm::ConstantPointerNull::get(ctx_.ptrType()), input1_ptr);

    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    ctx_.builder().CreateStore(llvm::ConstantPointerNull::get(ctx_.ptrType()), input2_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Add node to tape
    llvm::GlobalVariable* tape_global = ctx_.currentAdTape();
    if (tape_global) {
        llvm::Value* tape_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), tape_global);
        llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
        if (add_node_func) {
            ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
        }
    }

    return node_ptr;
}

// Record binary operation node (add, sub, mul, div) in computational graph
/**
 * @brief Record a binary AD-tape operation node (add/sub/mul/div/pow/max/min/atan2, ...) computing and storing its forward value.
 *
 * Loads the input nodes' values, dispatches on `op_type` to compute the
 * forward result (via LLVM FP ops or libm calls), allocates a new AD node
 * storing the op type, result value, zeroed gradient, both input pointers,
 * and a fresh node id, then appends it to the current AD tape if one is live.
 *
 * @param op_type AD_NODE_* opcode identifying the binary operation.
 * @param left_node pointer to the left operand's AD node.
 * @param right_node pointer to the right operand's AD node.
 * @return pointer to the newly allocated AD node, or nullptr on unknown op_type or null inputs.
 */
llvm::Value* AutodiffCodegen::recordADNodeBinary(uint32_t op_type, llvm::Value* left_node, llvm::Value* right_node) {
    if (!left_node || !right_node) return nullptr;

    llvm::StructType* ad_type = ctx_.adNodeType();

    // Load values from input nodes
    llvm::Value* left_value_ptr = ctx_.builder().CreateStructGEP(ad_type, left_node, 1);
    llvm::Value* left_value = ctx_.builder().CreateLoad(ctx_.doubleType(), left_value_ptr);

    llvm::Value* right_value_ptr = ctx_.builder().CreateStructGEP(ad_type, right_node, 1);
    llvm::Value* right_value = ctx_.builder().CreateLoad(ctx_.doubleType(), right_value_ptr);

    // Compute result value based on operation
    llvm::Value* result_value = nullptr;
    switch (op_type) {
        case 2: // AD_NODE_ADD
            result_value = ctx_.builder().CreateFAdd(left_value, right_value);
            break;
        case 3: // AD_NODE_SUB
            result_value = ctx_.builder().CreateFSub(left_value, right_value);
            break;
        case 4: // AD_NODE_MUL
            result_value = ctx_.builder().CreateFMul(left_value, right_value);
            break;
        case 5: // AD_NODE_DIV
            result_value = ctx_.builder().CreateFDiv(left_value, right_value);
            break;
        case 10: // AD_NODE_POW
            {
                llvm::Function* pow_func = getMathFunc("pow");
                if (!pow_func) return nullptr;
                result_value = ctx_.builder().CreateCall(pow_func, {left_value, right_value});
            }
            break;
        case 44: // AD_NODE_MAX
            {
                // max(a, b) = a if a > b else b
                llvm::Value* cmp = ctx_.builder().CreateFCmpOGT(left_value, right_value);
                result_value = ctx_.builder().CreateSelect(cmp, left_value, right_value);
            }
            break;
        case 45: // AD_NODE_MIN
            {
                // min(a, b) = a if a < b else b
                llvm::Value* cmp = ctx_.builder().CreateFCmpOLT(left_value, right_value);
                result_value = ctx_.builder().CreateSelect(cmp, left_value, right_value);
            }
            break;
        case AD_NODE_ATAN2:
            {
                llvm::Function* atan2_func = getMathFunc("atan2");
                if (!atan2_func) return nullptr;
                result_value = ctx_.builder().CreateCall(atan2_func, {left_value, right_value});
            }
            break;
        default:
            eshkol_warn("Unknown binary AD operation type: %u", op_type);
            return nullptr;
    }

    // Allocate new AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    // Set operation type
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), op_type), type_ptr);

    // Set computed value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(result_value, value_ptr);

    // Initialize gradient = 0.0
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(llvm::ConstantFP::get(ctx_.doubleType(), 0.0), grad_ptr);

    // Set input pointers
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    ctx_.builder().CreateStore(left_node, input1_ptr);

    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    ctx_.builder().CreateStore(right_node, input2_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Add to tape
    llvm::GlobalVariable* tape_global = ctx_.currentAdTape();
    if (tape_global) {
        llvm::Value* tape_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), tape_global);
        llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
        if (add_node_func) {
            ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
        }
    }

    return node_ptr;
}

/**
 * @brief Record a unary AD-tape operation node (sin/cos/exp/log/activations/etc.) computing and storing its forward value.
 *
 * Loads the input node's value, dispatches on `op_type` across scalar math
 * (sin, cos, exp, log, sqrt, abs, neg, tan, inverse trig/hyperbolic, log2/
 * log10/exp2/cbrt) and neural activations (relu, sigmoid, tanh, gelu,
 * leaky-relu, silu, elu/celu, selu, mish, hardswish, hardsigmoid, softplus,
 * square), allocates a new AD node with the computed value and a single
 * input pointer, and appends it to the current AD tape (guarded by a runtime
 * null check on the tape pointer) if one is live.
 *
 * @param op_type AD_NODE_* opcode identifying the unary operation.
 * @param input_node pointer to the operand's AD node.
 * @return pointer to the newly allocated AD node, or nullptr on unknown op_type or a null input.
 */
llvm::Value* AutodiffCodegen::recordADNodeUnary(uint32_t op_type, llvm::Value* input_node) {
    if (!input_node) return nullptr;

    llvm::StructType* ad_type = ctx_.adNodeType();

    // Load value from input node
    llvm::Value* input_value_ptr = ctx_.builder().CreateStructGEP(ad_type, input_node, 1);
    llvm::Value* input_value = ctx_.builder().CreateLoad(ctx_.doubleType(), input_value_ptr);

    // Compute result value based on operation
    llvm::Value* result_value = nullptr;
    switch (op_type) {
        case 6: // AD_NODE_SIN
            {
                llvm::Function* sin_func = getMathFunc("sin");
                if (!sin_func) return nullptr;
                result_value = ctx_.builder().CreateCall(sin_func, {input_value});
            }
            break;
        case 7: // AD_NODE_COS
            {
                llvm::Function* cos_func = getMathFunc("cos");
                if (!cos_func) return nullptr;
                result_value = ctx_.builder().CreateCall(cos_func, {input_value});
            }
            break;
        case 8: // AD_NODE_EXP
            {
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                result_value = ctx_.builder().CreateCall(exp_func, {input_value});
            }
            break;
        case 9: // AD_NODE_LOG
            {
                llvm::Function* log_func = getMathFunc("log");
                if (!log_func) return nullptr;
                result_value = ctx_.builder().CreateCall(log_func, {input_value});
            }
            break;
        case 11: // AD_NODE_NEG
            result_value = ctx_.builder().CreateFNeg(input_value);
            break;

        // === Activation functions (12-18) ===
        case 12: // AD_NODE_RELU
            {
                // relu(x) = max(0, x)
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* cmp = ctx_.builder().CreateFCmpOGT(input_value, zero);
                result_value = ctx_.builder().CreateSelect(cmp, input_value, zero);
            }
            break;
        case 13: // AD_NODE_SIGMOID
            {
                // sigmoid(x) = 1 / (1 + exp(-x))
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* neg_x = ctx_.builder().CreateFNeg(input_value);
                llvm::Value* exp_neg_x = ctx_.builder().CreateCall(exp_func, {neg_x});
                llvm::Value* one_plus = ctx_.builder().CreateFAdd(
                    llvm::ConstantFP::get(ctx_.doubleType(), 1.0), exp_neg_x);
                result_value = ctx_.builder().CreateFDiv(
                    llvm::ConstantFP::get(ctx_.doubleType(), 1.0), one_plus);
            }
            break;
        case 15: // AD_NODE_TANH
            {
                // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* two_x = ctx_.builder().CreateFMul(
                    llvm::ConstantFP::get(ctx_.doubleType(), 2.0), input_value);
                llvm::Value* exp_2x = ctx_.builder().CreateCall(exp_func, {two_x});
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* numer = ctx_.builder().CreateFSub(exp_2x, one);
                llvm::Value* denom = ctx_.builder().CreateFAdd(exp_2x, one);
                result_value = ctx_.builder().CreateFDiv(numer, denom);
            }
            break;
        case 16: // AD_NODE_GELU
            {
                // GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* sqrt_2_pi = llvm::ConstantFP::get(ctx_.doubleType(), 0.7978845608028654);
                llvm::Value* coeff = llvm::ConstantFP::get(ctx_.doubleType(), 0.044715);
                llvm::Value* x_cubed = ctx_.builder().CreateFMul(input_value,
                    ctx_.builder().CreateFMul(input_value, input_value));
                llvm::Value* inner = ctx_.builder().CreateFMul(sqrt_2_pi,
                    ctx_.builder().CreateFAdd(input_value,
                        ctx_.builder().CreateFMul(coeff, x_cubed)));
                // tanh via exp
                llvm::Value* two_inner = ctx_.builder().CreateFMul(
                    llvm::ConstantFP::get(ctx_.doubleType(), 2.0), inner);
                llvm::Value* exp_2x = ctx_.builder().CreateCall(exp_func, {two_inner});
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* tanh_val = ctx_.builder().CreateFDiv(
                    ctx_.builder().CreateFSub(exp_2x, one),
                    ctx_.builder().CreateFAdd(exp_2x, one));
                result_value = ctx_.builder().CreateFMul(
                    llvm::ConstantFP::get(ctx_.doubleType(), 0.5),
                    ctx_.builder().CreateFMul(input_value,
                        ctx_.builder().CreateFAdd(one, tanh_val)));
            }
            break;
        case 17: // AD_NODE_LEAKY_RELU
            {
                // leaky_relu(x) = x > 0 ? x : 0.01 * x
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* leak = llvm::ConstantFP::get(ctx_.doubleType(), 0.01);
                llvm::Value* cmp = ctx_.builder().CreateFCmpOGT(input_value, zero);
                llvm::Value* leaked = ctx_.builder().CreateFMul(leak, input_value);
                result_value = ctx_.builder().CreateSelect(cmp, input_value, leaked);
            }
            break;
        case 18: // AD_NODE_SILU (Swish)
            {
                // silu(x) = x * sigmoid(x) = x / (1 + exp(-x))
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* neg_x = ctx_.builder().CreateFNeg(input_value);
                llvm::Value* exp_neg_x = ctx_.builder().CreateCall(exp_func, {neg_x});
                llvm::Value* one_plus = ctx_.builder().CreateFAdd(
                    llvm::ConstantFP::get(ctx_.doubleType(), 1.0), exp_neg_x);
                result_value = ctx_.builder().CreateFDiv(input_value, one_plus);
            }
            break;

        // === Additional math operations (41-44) ===
        case 41: // AD_NODE_SQRT
            {
                llvm::Function* sqrt_func = getMathFunc("sqrt");
                if (!sqrt_func) return nullptr;
                result_value = ctx_.builder().CreateCall(sqrt_func, {input_value});
            }
            break;
        case 42: // AD_NODE_ABS
            {
                llvm::Function* fabs_func = getMathFunc("fabs");
                if (!fabs_func) return nullptr;
                result_value = ctx_.builder().CreateCall(fabs_func, {input_value});
            }
            break;
        case 43: // AD_NODE_SQUARE
            {
                result_value = ctx_.builder().CreateFMul(input_value, input_value);
            }
            break;

        // === Phase 4 activation functions (46-53) ===
        case 46: // AD_NODE_ELU
        case 53: // AD_NODE_CELU
            {
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_value});
                llvm::Value* neg_val = ctx_.builder().CreateFSub(exp_val, one);
                llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_value, zero);
                result_value = ctx_.builder().CreateSelect(is_positive, input_value, neg_val);
            }
            break;
        case 47: // AD_NODE_SELU
            {
                llvm::Function* exp_func = getMathFunc("exp");
                if (!exp_func) return nullptr;
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* selu_lambda = llvm::ConstantFP::get(ctx_.doubleType(), 1.0507009873554804934193349852946);
                llvm::Value* selu_alpha = llvm::ConstantFP::get(ctx_.doubleType(), 1.6732632423543772848170429916717);
                llvm::Value* pos_val = ctx_.builder().CreateFMul(selu_lambda, input_value);
                llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_value});
                llvm::Value* exp_minus_1 = ctx_.builder().CreateFSub(exp_val, one);
                llvm::Value* neg_val = ctx_.builder().CreateFMul(selu_lambda,
                    ctx_.builder().CreateFMul(selu_alpha, exp_minus_1));
                llvm::Value* is_positive = ctx_.builder().CreateFCmpOGT(input_value, zero);
                result_value = ctx_.builder().CreateSelect(is_positive, pos_val, neg_val);
            }
            break;
        case 48: // AD_NODE_MISH
            {
                llvm::Function* exp_func = getMathFunc("exp");
                llvm::Function* log_func = getMathFunc("log");
                llvm::Function* tanh_func = getMathFunc("tanh");
                if (!exp_func || !log_func || !tanh_func) return nullptr;
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_value});
                llvm::Value* softplus = ctx_.builder().CreateCall(log_func,
                    {ctx_.builder().CreateFAdd(one, exp_val)});
                llvm::Value* tanh_softplus = ctx_.builder().CreateCall(tanh_func, {softplus});
                result_value = ctx_.builder().CreateFMul(input_value, tanh_softplus);
            }
            break;
        case 49: // AD_NODE_HARDSWISH
            {
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
                llvm::Value* six = llvm::ConstantFP::get(ctx_.doubleType(), 6.0);
                llvm::Value* x_plus_3 = ctx_.builder().CreateFAdd(input_value, three);
                llvm::Value* divided = ctx_.builder().CreateFDiv(x_plus_3, six);
                llvm::Value* clamped_low = ctx_.builder().CreateSelect(
                    ctx_.builder().CreateFCmpOGT(divided, zero), divided, zero);
                llvm::Value* hard_sigmoid = ctx_.builder().CreateSelect(
                    ctx_.builder().CreateFCmpOLT(clamped_low, one), clamped_low, one);
                result_value = ctx_.builder().CreateFMul(input_value, hard_sigmoid);
            }
            break;
        case 50: // AD_NODE_HARDSIGMOID
            {
                llvm::Value* zero = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* three = llvm::ConstantFP::get(ctx_.doubleType(), 3.0);
                llvm::Value* six = llvm::ConstantFP::get(ctx_.doubleType(), 6.0);
                llvm::Value* x_plus_3 = ctx_.builder().CreateFAdd(input_value, three);
                llvm::Value* divided = ctx_.builder().CreateFDiv(x_plus_3, six);
                llvm::Value* clamped_low = ctx_.builder().CreateSelect(
                    ctx_.builder().CreateFCmpOGT(divided, zero), divided, zero);
                result_value = ctx_.builder().CreateSelect(
                    ctx_.builder().CreateFCmpOLT(clamped_low, one), clamped_low, one);
            }
            break;
        case 51: // AD_NODE_SOFTPLUS
            {
                llvm::Function* exp_func = getMathFunc("exp");
                llvm::Function* log_func = getMathFunc("log");
                if (!exp_func || !log_func) return nullptr;
                llvm::Value* one = llvm::ConstantFP::get(ctx_.doubleType(), 1.0);
                llvm::Value* exp_val = ctx_.builder().CreateCall(exp_func, {input_value});
                result_value = ctx_.builder().CreateCall(log_func,
                    {ctx_.builder().CreateFAdd(one, exp_val)});
            }
            break;

        // === Complete math functions (54-66) ===
        case 54: // AD_NODE_TAN
            {
                llvm::Function* tan_func = getMathFunc("tan");
                if (!tan_func) return nullptr;
                result_value = ctx_.builder().CreateCall(tan_func, {input_value});
            }
            break;
        case 55: // AD_NODE_ASIN
            {
                llvm::Function* asin_func = getMathFunc("asin");
                if (!asin_func) return nullptr;
                result_value = ctx_.builder().CreateCall(asin_func, {input_value});
            }
            break;
        case 56: // AD_NODE_ACOS
            {
                llvm::Function* acos_func = getMathFunc("acos");
                if (!acos_func) return nullptr;
                result_value = ctx_.builder().CreateCall(acos_func, {input_value});
            }
            break;
        case 57: // AD_NODE_ATAN
            {
                llvm::Function* atan_func = getMathFunc("atan");
                if (!atan_func) return nullptr;
                result_value = ctx_.builder().CreateCall(atan_func, {input_value});
            }
            break;
        case 58: // AD_NODE_SINH
            {
                llvm::Function* sinh_func = getMathFunc("sinh");
                if (!sinh_func) return nullptr;
                result_value = ctx_.builder().CreateCall(sinh_func, {input_value});
            }
            break;
        case 59: // AD_NODE_COSH
            {
                llvm::Function* cosh_func = getMathFunc("cosh");
                if (!cosh_func) return nullptr;
                result_value = ctx_.builder().CreateCall(cosh_func, {input_value});
            }
            break;
        case 60: // AD_NODE_ASINH
            {
                llvm::Function* asinh_func = getMathFunc("asinh");
                if (!asinh_func) return nullptr;
                result_value = ctx_.builder().CreateCall(asinh_func, {input_value});
            }
            break;
        case 61: // AD_NODE_ACOSH
            {
                llvm::Function* acosh_func = getMathFunc("acosh");
                if (!acosh_func) return nullptr;
                result_value = ctx_.builder().CreateCall(acosh_func, {input_value});
            }
            break;
        case 62: // AD_NODE_ATANH
            {
                llvm::Function* atanh_func = getMathFunc("atanh");
                if (!atanh_func) return nullptr;
                result_value = ctx_.builder().CreateCall(atanh_func, {input_value});
            }
            break;
        case 63: // AD_NODE_LOG10
            {
                llvm::Function* log10_func = getMathFunc("log10");
                if (!log10_func) return nullptr;
                result_value = ctx_.builder().CreateCall(log10_func, {input_value});
            }
            break;
        case 64: // AD_NODE_LOG2
            {
                llvm::Function* log2_func = getMathFunc("log2");
                if (!log2_func) return nullptr;
                result_value = ctx_.builder().CreateCall(log2_func, {input_value});
            }
            break;
        case 65: // AD_NODE_EXP2
            {
                llvm::Function* exp2_func = getMathFunc("exp2");
                if (!exp2_func) return nullptr;
                result_value = ctx_.builder().CreateCall(exp2_func, {input_value});
            }
            break;
        case 66: // AD_NODE_CBRT
            {
                llvm::Function* cbrt_func = getMathFunc("cbrt");
                if (!cbrt_func) return nullptr;
                result_value = ctx_.builder().CreateCall(cbrt_func, {input_value});
            }
            break;

        default:
            eshkol_warn("Unknown unary AD operation type: %u", op_type);
            return nullptr;
    }

    // Allocate new AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    // Set operation type
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), op_type), type_ptr);

    // Set computed value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(result_value, value_ptr);

    // Initialize gradient = 0.0
    llvm::Value* grad_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2);
    ctx_.builder().CreateStore(llvm::ConstantFP::get(ctx_.doubleType(), 0.0), grad_ptr);

    // Set input1 pointer (for unary operations)
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    ctx_.builder().CreateStore(input_node, input1_ptr);

    // Set input2 to null (unary operation has only one input)
    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    ctx_.builder().CreateStore(llvm::ConstantPointerNull::get(ctx_.ptrType()), input2_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Add to tape - use global runtime tape pointer with null check
    llvm::GlobalVariable* tape_global = ctx_.currentAdTape();
    if (tape_global) {
        llvm::Value* tape_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), tape_global);
        llvm::Value* tape_not_null = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreatePtrToInt(tape_ptr, ctx_.int64Type()),
            llvm::ConstantInt::get(ctx_.int64Type(), 0));

        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* add_to_tape = llvm::BasicBlock::Create(ctx_.context(), "add_unary_to_tape", current_func);
        llvm::BasicBlock* skip_tape = llvm::BasicBlock::Create(ctx_.context(), "skip_unary_tape", current_func);

        ctx_.builder().CreateCondBr(tape_not_null, add_to_tape, skip_tape);

        ctx_.builder().SetInsertPoint(add_to_tape);
        llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
        if (add_node_func) {
            ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
        }
        ctx_.builder().CreateBr(skip_tape);

        ctx_.builder().SetInsertPoint(skip_tape);
    }

    return node_ptr;
}

// === Tensor AD Node Recording ===

/**
 * @brief Allocate and record a tensor-valued AD-tape node, populating all extended fields (tensor value/gradient, up to 4 inputs, saved tensors, shape/ndim, params).
 *
 * Unlike recordADNodeBinary/Unary, this does not compute a forward scalar
 * value (field 1 stays 0.0; the tensor result lives in field 6); callers pass
 * the already-computed tensor result and any saved intermediates needed by
 * the backward pass. Appends the node to the current AD tape (behind a
 * runtime null check) if one is live.
 *
 * @param op_type AD_NODE_* opcode identifying the tensor operation.
 * @param input1 first input AD node (or nullptr).
 * @param input2 second input AD node (or nullptr).
 * @param input3 third input AD node (or nullptr).
 * @param input4 fourth input AD node (or nullptr).
 * @param tensor_result the computed tensor result value.
 * @param saved_tensors pointer to any tensors the backward pass needs saved.
 * @param num_saved count of saved tensors.
 * @param shape the result tensor's shape.
 * @param ndim the result tensor's rank.
 * @return pointer to the newly allocated AD node, or nullptr on allocation failure.
 */
llvm::Value* AutodiffCodegen::recordADNodeTensor(
    uint32_t op_type,
    llvm::Value* input1, llvm::Value* input2,
    llvm::Value* input3, llvm::Value* input4,
    llvm::Value* tensor_result,
    llvm::Value* saved_tensors, llvm::Value* num_saved,
    llvm::Value* shape, llvm::Value* ndim)
{
    llvm::StructType* ad_type = ctx_.adNodeType();
    auto null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
    auto zero_i64 = llvm::ConstantInt::get(ctx_.int64Type(), 0);
    auto zero_f64 = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    // Allocate new AD node
    llvm::Value* arena_ptr = getArenaPtr();
    if (!arena_ptr) return nullptr;

    llvm::Function* alloc_func = mem_.getArenaAllocateAdNodeWithHeader();
    if (!alloc_func) return nullptr;

    llvm::Value* node_ptr = ctx_.builder().CreateCall(alloc_func, {arena_ptr});

    // Field 0: type
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int32Type(), op_type),
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0));

    // Field 1: value = 0.0 (tensor ops use tensor_value instead)
    ctx_.builder().CreateStore(zero_f64,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1));

    // Field 2: gradient = 0.0
    ctx_.builder().CreateStore(zero_f64,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2));

    // Field 3: input1
    ctx_.builder().CreateStore(input1 ? input1 : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3));

    // Field 4: input2
    ctx_.builder().CreateStore(input2 ? input2 : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4));

    // Field 5: id
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++),
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5));

    // Field 6: tensor_value
    ctx_.builder().CreateStore(tensor_result ? tensor_result : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 6));

    // Field 7: tensor_gradient = null (allocated during backward)
    ctx_.builder().CreateStore(null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 7));

    // Field 8: input3
    ctx_.builder().CreateStore(input3 ? input3 : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 8));

    // Field 9: input4
    ctx_.builder().CreateStore(input4 ? input4 : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 9));

    // Field 10: saved_tensors
    ctx_.builder().CreateStore(saved_tensors ? saved_tensors : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 10));

    // Field 11: num_saved
    ctx_.builder().CreateStore(num_saved ? num_saved : zero_i64,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 11));

    // Field 12: params (zero-initialized array, caller sets specific values)
    llvm::ArrayType* params_type = llvm::ArrayType::get(ctx_.int64Type(), 6);
    llvm::Value* params_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 12);
    for (unsigned i = 0; i < 6; i++) {
        llvm::Value* elem_ptr = ctx_.builder().CreateConstGEP2_32(params_type, params_ptr, 0, i);
        ctx_.builder().CreateStore(zero_i64, elem_ptr);
    }

    // Field 13: shape
    ctx_.builder().CreateStore(shape ? shape : null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 13));

    // Field 14: ndim
    ctx_.builder().CreateStore(ndim ? ndim : zero_i64,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 14));

    // Add to tape
    llvm::GlobalVariable* tape_global = ctx_.currentAdTape();
    if (tape_global) {
        llvm::Value* tape_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), tape_global);
        llvm::Value* tape_not_null = ctx_.builder().CreateICmpNE(
            ctx_.builder().CreatePtrToInt(tape_ptr, ctx_.int64Type()),
            llvm::ConstantInt::get(ctx_.int64Type(), 0));

        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* add_block = llvm::BasicBlock::Create(
            ctx_.context(), "add_tensor_to_tape", current_func);
        llvm::BasicBlock* skip_block = llvm::BasicBlock::Create(
            ctx_.context(), "skip_tensor_tape", current_func);

        ctx_.builder().CreateCondBr(tape_not_null, add_block, skip_block);

        ctx_.builder().SetInsertPoint(add_block);
        llvm::Function* add_node_func = mem_.getArenaTapeAddNode();
        if (add_node_func) {
            ctx_.builder().CreateCall(add_node_func, {tape_ptr, node_ptr});
        }
        ctx_.builder().CreateBr(skip_block);

        ctx_.builder().SetInsertPoint(skip_block);
    }

    return node_ptr;
}

llvm::Value* AutodiffCodegen::emitDenseTensorOperand(
    llvm::Value* existing_node,
    llvm::Value* elems, llvm::Value* total,
    llvm::Value* shape, llvm::Value* ndim,
    llvm::Value** out_dense,
    const std::string& name)
{
    if (!elems || !total || !out_dense) return nullptr;
    *out_dense = nullptr;

    auto& b = ctx_.builder();
    llvm::Value* arena_ptr = getArenaPtr();
    llvm::Function* raw_alloc = mem_.getArenaAllocate();
    if (!arena_ptr || !raw_alloc) return nullptr;

    llvm::Function* fn = b.GetInsertBlock()->getParent();
    auto null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());

    // ── Already dense? ───────────────────────────────────────────────────
    // An operand produced by another dense tensor op arrives as an AD-node
    // handle whose tensor_value IS the f64 buffer.  Packing it would copy
    // plain doubles and record NULL scalar slots, i.e. would silently sever
    // the chain.  Reuse the node instead: that is what makes dense op chains
    // (matmul of a matmul) O(1) per op rather than O(1) at the ends only.
    llvm::BasicBlock* reuse_bb = llvm::BasicBlock::Create(ctx_.context(), name + "_reuse", fn);
    llvm::BasicBlock* pack_bb  = llvm::BasicBlock::Create(ctx_.context(), name + "_pack", fn);
    llvm::BasicBlock* join_bb  = llvm::BasicBlock::Create(ctx_.context(), name + "_join", fn);

    llvm::Value* have_node = existing_node
        ? b.CreateICmpNE(existing_node, null_ptr)
        : llvm::ConstantInt::getFalse(ctx_.context());
    llvm::BasicBlock* entry_bb = b.GetInsertBlock();
    b.CreateCondBr(have_node, reuse_bb, pack_bb);

    b.SetInsertPoint(reuse_bb);
    llvm::Value* reuse_dense = null_ptr;
    if (existing_node) {
        reuse_dense = b.CreateLoad(ctx_.ptrType(),
            b.CreateStructGEP(ctx_.adNodeType(), existing_node,
                              TypeSystem::AD_NODE_TENSOR_VALUE_IDX));
    }
    // A CALLABLE AD node with no tensor_value is a SCALAR node, not a dense
    // tensor: fall back to packing the element slots we were handed.
    llvm::Value* reuse_ok = b.CreateICmpNE(reuse_dense, null_ptr);
    llvm::BasicBlock* reuse_yes = llvm::BasicBlock::Create(ctx_.context(), name + "_reuse_ok", fn);
    b.CreateCondBr(reuse_ok, reuse_yes, pack_bb);
    b.SetInsertPoint(reuse_yes);
    llvm::BasicBlock* reuse_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    // ── Pack: densify element slots that may hold scalar AD-node pointers ──
    b.SetInsertPoint(pack_bb);
    llvm::Value* eight = llvm::ConstantInt::get(ctx_.int64Type(), 8);
    llvm::Value* bytes = b.CreateMul(total, eight);
    llvm::Value* dense = b.CreateCall(raw_alloc, {arena_ptr, bytes}, name + "_dense");
    llvm::Value* slots = b.CreateCall(raw_alloc, {arena_ptr, bytes}, name + "_slots");

    llvm::Value* idx = b.CreateAlloca(ctx_.int64Type(), nullptr, name + "_i");
    b.CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), 0), idx);

    llvm::BasicBlock* cond = llvm::BasicBlock::Create(ctx_.context(), name + "_cond", fn);
    llvm::BasicBlock* body = llvm::BasicBlock::Create(ctx_.context(), name + "_body", fn);
    llvm::BasicBlock* exit = llvm::BasicBlock::Create(ctx_.context(), name + "_exit", fn);
    b.CreateBr(cond);

    b.SetInsertPoint(cond);
    llvm::Value* i = b.CreateLoad(ctx_.int64Type(), idx);
    b.CreateCondBr(b.CreateICmpULT(i, total), body, exit);

    b.SetInsertPoint(body);
    llvm::Value* bits = b.CreateLoad(ctx_.int64Type(),
        b.CreateGEP(ctx_.int64Type(), elems, i));

    // Case 1: a small non-negative integer stored raw.  The scalarizing path
    // decodes these with SIToFP; mirror it exactly so the two paths agree on
    // the PRIMAL as well as on the gradient.
    llvm::Value* is_small = b.CreateICmpULT(bits,
        llvm::ConstantInt::get(ctx_.int64Type(), 1000));

    llvm::BasicBlock* small_bb = llvm::BasicBlock::Create(ctx_.context(), name + "_small", fn);
    llvm::BasicBlock* probe_bb = llvm::BasicBlock::Create(ctx_.context(), name + "_probe", fn);
    llvm::BasicBlock* node_bb  = llvm::BasicBlock::Create(ctx_.context(), name + "_node", fn);
    llvm::BasicBlock* dbl_bb   = llvm::BasicBlock::Create(ctx_.context(), name + "_double", fn);
    llvm::BasicBlock* store_bb = llvm::BasicBlock::Create(ctx_.context(), name + "_store", fn);
    b.CreateCondBr(is_small, small_bb, probe_bb);

    b.SetInsertPoint(small_bb);
    llvm::Value* small_val = b.CreateSIToFP(bits, ctx_.doubleType());
    b.CreateBr(store_bb);
    llvm::BasicBlock* small_exit = b.GetInsertBlock();

    // Case 2: a live AD node.  Residency-first -- eshkol_ad_node_probe
    // establishes that the address lies in the AD arena and only then reads
    // the tag, so a subnormal double's bit pattern is rejected without a load
    // through it.
    b.SetInsertPoint(probe_bb);
    llvm::Value* is_node = emitAdNodeProbe(bits, /*any type=*/-1);
    b.CreateCondBr(is_node, node_bb, dbl_bb);

    b.SetInsertPoint(node_bb);
    llvm::Value* node = b.CreateIntToPtr(bits, ctx_.ptrType());
    llvm::Value* node_val = b.CreateLoad(ctx_.doubleType(),
        b.CreateStructGEP(ctx_.adNodeType(), node, 1));
    b.CreateBr(store_bb);
    llvm::BasicBlock* node_exit = b.GetInsertBlock();

    // Case 3: an ordinary f64 bit pattern.
    b.SetInsertPoint(dbl_bb);
    llvm::Value* dbl_val = b.CreateBitCast(bits, ctx_.doubleType());
    b.CreateBr(store_bb);
    llvm::BasicBlock* dbl_exit = b.GetInsertBlock();

    b.SetInsertPoint(store_bb);
    llvm::PHINode* val_phi = b.CreatePHI(ctx_.doubleType(), 3, name + "_val");
    val_phi->addIncoming(small_val, small_exit);
    val_phi->addIncoming(node_val, node_exit);
    val_phi->addIncoming(dbl_val, dbl_exit);
    llvm::PHINode* node_phi = b.CreatePHI(ctx_.ptrType(), 3, name + "_slot");
    node_phi->addIncoming(null_ptr, small_exit);
    node_phi->addIncoming(node, node_exit);
    node_phi->addIncoming(null_ptr, dbl_exit);

    b.CreateStore(val_phi, b.CreateGEP(ctx_.doubleType(), dense, i));
    b.CreateStore(node_phi, b.CreateGEP(ctx_.ptrType(), slots, i));
    b.CreateStore(b.CreateAdd(i, llvm::ConstantInt::get(ctx_.int64Type(), 1)), idx);
    b.CreateBr(cond);

    b.SetInsertPoint(exit);
    // The source tensor's shape may belong to a lexical region. Copy it into
    // the tape-home arena through one runtime accessor before retaining it.
    llvm::FunctionCallee copy_shape = ctx_.module().getOrInsertFunction(
        "eshkol_ad_copy_shape_to_home",
        llvm::FunctionType::get(ctx_.ptrType(),
            {ctx_.ptrType(), ctx_.int64Type()}, false));
    llvm::Value* shape_home = shape
        ? b.CreateCall(copy_shape, {shape, ndim}, name + "_shape_home")
        : nullptr;
    llvm::Value* pack = recordADNodeTensor(
        static_cast<uint32_t>(AD_NODE_TENSOR_PACK),
        nullptr, nullptr, nullptr, nullptr,
        dense,            // tensor_value: the dense f64 view of this operand
        slots, total,     // saved_tensors: the scalar node each element came from
        shape_home, ndim);
    if (!pack) return nullptr;

    // params[0] mirrors num_saved so the backward can bound its scatter
    // without trusting a shape array it does not own.
    llvm::ArrayType* params_type = llvm::ArrayType::get(ctx_.int64Type(), 6);
    llvm::Value* params_ptr = b.CreateStructGEP(ctx_.adNodeType(), pack, 12);
    b.CreateStore(total, b.CreateConstGEP2_32(params_type, params_ptr, 0, 0));
    llvm::BasicBlock* pack_exit = b.GetInsertBlock();
    b.CreateBr(join_bb);

    b.SetInsertPoint(join_bb);
    llvm::PHINode* dense_phi = b.CreatePHI(ctx_.ptrType(), 2, name + "_buf");
    dense_phi->addIncoming(reuse_dense, reuse_exit);
    dense_phi->addIncoming(dense, pack_exit);
    llvm::PHINode* out_node = b.CreatePHI(ctx_.ptrType(), 2, name + "_node");
    out_node->addIncoming(existing_node ? existing_node : null_ptr, reuse_exit);
    out_node->addIncoming(pack, pack_exit);

    (void)entry_bb;
    *out_dense = dense_phi;
    return out_node;
}

// === Custom scalar VJP AD Node Recording ===

/**
 * @brief Allocate and append an AD_NODE_CUSTOM scalar node.
 *
 * The external descriptor owns the complete multi-input edge list because a
 * scalar ad_node_t has only input1/input2 fields.  We deliberately keep those
 * legacy binary fields null and save the descriptor as the sole saved tensor;
 * the runtime custom-backward helper reads it and accumulates into every input.
 */
llvm::Value* AutodiffCodegen::recordADNodeCustom(
    llvm::Value* value,
    llvm::Value* inputs,
    llvm::Value* input_count,
    llvm::Value* custom_vjp)
{
    if (!value || !inputs || !input_count || !custom_vjp) return nullptr;

    llvm::Value* arena_ptr = getArenaPtr();
    llvm::Function* node_alloc = mem_.getArenaAllocateAdNodeWithHeader();
    llvm::Function* raw_alloc = mem_.getArenaAllocate();
    if (!arena_ptr || !node_alloc || !raw_alloc) return nullptr;

    llvm::StructType* ad_type = ctx_.adNodeType();
    auto null_ptr = llvm::ConstantPointerNull::get(ctx_.ptrType());
    auto zero_f64 = llvm::ConstantFP::get(ctx_.doubleType(), 0.0);

    llvm::Value* node_ptr = ctx_.builder().CreateCall(node_alloc, {arena_ptr});
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int32Type(), static_cast<int>(AD_NODE_CUSTOM)),
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0));
    ctx_.builder().CreateStore(value,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1));
    ctx_.builder().CreateStore(zero_f64,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 2));
    ctx_.builder().CreateStore(null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3));
    ctx_.builder().CreateStore(null_ptr,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4));
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++),
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5));

    // saved_tensors is always a one-slot arena allocation for custom nodes.
    llvm::Value* saved_slots = ctx_.builder().CreateCall(raw_alloc, {
        arena_ptr,
        llvm::ConstantInt::get(ctx_.int64Type(), sizeof(void*))
    });
    llvm::Value* saved_slots_typed = ctx_.builder().CreatePointerCast(
        saved_slots, ctx_.ptrType());
    ctx_.builder().CreateStore(custom_vjp, saved_slots_typed);
    ctx_.builder().CreateStore(saved_slots_typed,
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 10));
    ctx_.builder().CreateStore(
        llvm::ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ad_type, node_ptr, 11));

    // `inputs` and `input_count` are carried by custom_vjp->inputs/n. Keeping
    // the explicit parameters in this builder makes the tape-lifetime contract
    // visible at the compiler call site and prevents accidental stack storage.
    (void)inputs;
    (void)input_count;

    llvm::GlobalVariable* tape_global = ctx_.currentAdTape();
    if (tape_global) {
        llvm::Value* tape_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), tape_global);
        llvm::Value* tape_not_null = ctx_.builder().CreateICmpNE(
            tape_ptr, llvm::ConstantPointerNull::get(ctx_.ptrType()));
        llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
        llvm::BasicBlock* add_block = llvm::BasicBlock::Create(
            ctx_.context(), "add_custom_to_tape", current_func);
        llvm::BasicBlock* skip_block = llvm::BasicBlock::Create(
            ctx_.context(), "skip_custom_tape", current_func);
        ctx_.builder().CreateCondBr(tape_not_null, add_block, skip_block);

        ctx_.builder().SetInsertPoint(add_block);
        if (llvm::Function* add_node = mem_.getArenaTapeAddNode()) {
            ctx_.builder().CreateCall(add_node, {tape_ptr, node_ptr});
        }
        ctx_.builder().CreateBr(skip_block);
        ctx_.builder().SetInsertPoint(skip_block);
    }

    return node_ptr;
}

// === Tensor Gradient Accumulation ===

/**
 * @brief Accumulate a tensor-valued gradient into an AD node via the runtime helper `eshkol_accumulate_tensor_grad`, guarded by a null check on the node pointer.
 *
 * @param node_ptr target AD node (tensor-valued).
 * @param grad_tensor gradient tensor to add.
 * @param num_elements element count of the gradient tensor.
 */
void AutodiffCodegen::accumulateTensorGradient(
    llvm::Value* node_ptr, llvm::Value* grad_tensor, llvm::Value* num_elements)
{
    if (!node_ptr || !grad_tensor || !num_elements) return;

    // Declare the runtime function if not already declared
    llvm::Module* mod = ctx_.builder().GetInsertBlock()->getModule();
    llvm::Function* accum_func = mod->getFunction("eshkol_accumulate_tensor_grad");
    if (!accum_func) {
        llvm::FunctionType* ft = llvm::FunctionType::get(
            ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type()},
            false);
        accum_func = llvm::Function::Create(
            ft, llvm::Function::ExternalLinkage,
            "eshkol_accumulate_tensor_grad", mod);
    }

    // Null check on node_ptr
    llvm::Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    llvm::BasicBlock* accum_block = llvm::BasicBlock::Create(
        ctx_.context(), "accum_tensor_grad", current_func);
    llvm::BasicBlock* skip_block = llvm::BasicBlock::Create(
        ctx_.context(), "skip_tensor_grad", current_func);

    llvm::Value* is_null = ctx_.builder().CreateICmpEQ(
        node_ptr, llvm::ConstantPointerNull::get(ctx_.ptrType()));
    ctx_.builder().CreateCondBr(is_null, skip_block, accum_block);

    ctx_.builder().SetInsertPoint(accum_block);
    ctx_.builder().CreateCall(accum_func, {node_ptr, grad_tensor, num_elements});
    ctx_.builder().CreateBr(skip_block);

    ctx_.builder().SetInsertPoint(skip_block);
}

/**
 * @brief Allocate a reverse-mode AD tape node of type AD_NODE_VARIABLE (an independent variable, gradient computed during backward pass).
 *
 * Converts an integer value to double if needed, allocates the node,
 * zero-initializes its gradient and input pointers (variables have no
 * inputs), and assigns it a fresh node id. Unlike operation nodes, variables
 * are NOT added to the tape (they are tracked separately).
 *
 * @param value the variable's initial value (double, or integer to be converted).
 * @param var_index index of this variable among the differentiated function's parameters (unused by the body but retained for the interface).
 * @return pointer to the newly allocated AD node, or nullptr on failure.
 */
llvm::Value* AutodiffCodegen::createADVariable(llvm::Value* value, size_t var_index) {
    (void)var_index;
    return createADVariableInArena(value, getArenaPtr());
}

llvm::Value* AutodiffCodegen::createADVariableInArena(llvm::Value* value, llvm::Value* owner_arena) {
    if (!value) return nullptr;

    // Convert value to double if needed
    if (value->getType()->isIntegerTy()) {
        value = ctx_.builder().CreateSIToFP(value, ctx_.doubleType());
    }

    // A seed can be created before its tape becomes the active recording
    // context. Allocate it in the explicitly selected arena so a region
    // entered by the differentiated function can still recognize its slots.
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Function* allocate = mem_.getArenaAllocateWithHeader();
    if (!allocate || !owner_arena) return nullptr;
    auto* size_type = allocate->getFunctionType()->getParamType(1);
    auto size = ctx_.module().getDataLayout().getTypeAllocSize(ad_type).getFixedValue();
    llvm::Value* node_ptr = ctx_.builder().CreateCall(allocate, {
        owner_arena, llvm::ConstantInt::get(size_type, size),
        ctx_.builder().getInt8(CALLABLE_SUBTYPE_AD_NODE), ctx_.builder().getInt8(0)});
    ctx_.builder().CreateStore(llvm::Constant::getNullValue(ad_type), node_ptr);

    // Set type = AD_NODE_VARIABLE (1)
    llvm::Value* type_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 0);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int32Type(), 1), type_ptr);

    // Set value
    llvm::Value* value_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 1);
    ctx_.builder().CreateStore(value, value_ptr);

    // Set node ID
    llvm::Value* id_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 5);
    ctx_.builder().CreateStore(llvm::ConstantInt::get(ctx_.int64Type(), next_node_id_++), id_ptr);

    // Variables are NOT added to tape (they're stored separately)

    return node_ptr;
}

/** @brief Load an AD node's input1 pointer field (struct field 3). */
llvm::Value* AutodiffCodegen::loadNodeInput1(llvm::Value* node_ptr) {
    if (!node_ptr) return nullptr;
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* input1_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 3);
    return ctx_.builder().CreateLoad(ctx_.ptrType(), input1_ptr);
}

/** @brief Load an AD node's input2 pointer field (struct field 4). */
llvm::Value* AutodiffCodegen::loadNodeInput2(llvm::Value* node_ptr) {
    if (!node_ptr) return nullptr;
    llvm::StructType* ad_type = ctx_.adNodeType();
    llvm::Value* input2_ptr = ctx_.builder().CreateStructGEP(ad_type, node_ptr, 4);
    return ctx_.builder().CreateLoad(ctx_.ptrType(), input2_ptr);
}

/**
 * @brief Resolve an AD operator's differentiand to a runtime CALLABLE tagged value by evaluating the expression.
 *
 * ESH-0369. The higher-order AD forms need a first-class callable whenever the
 * differentiand is a *value* rather than a compile-time-known llvm::Function*.
 * The predecessor of this helper (open-coded, once per AD operator) first
 * required `func_ast->type == ESHKOL_VAR` and then matched the bound
 * llvm::Value against a whitelist of subclasses. Both tests classify by the
 * wrong thing:
 *
 *   - the ESHKOL_VAR gate rejects every *unnamed* differentiand outright, so
 *     `(derivative (derivative f))` and `(derivative (car fs))` could never
 *     resolve — no whitelist entry can fix that, because there is no binding
 *     to inspect;
 *   - the value-shape whitelist encodes where the compiler happened to put a
 *     binding (argument slot / alloca / global / already-loaded value), which
 *     is an artifact of the storage decision, not of the language.
 *
 * There is already exactly one authority on what an expression evaluates to —
 * the ordinary expression codegen — so ask it, then coerce to a tagged value.
 * Every shape (named or not, local or global, parameter or computed) resolves
 * through the same path, and a shape nobody enumerated resolves too.
 *
 * Emits at the CURRENT insert point: the differentiand must be evaluated where
 * the AD form appears, exactly once, before any wrapper function is created.
 */
// Whether the differentiand is known at compile time to take a rest list: an
// inline (lambda args ...) / (lambda (a . r) ...), or a name bound by
// (define (f . args) ...) / (define f (lambda args ...)).
bool AutodiffCodegen::differentiandIsVariadic(const eshkol_ast_t* func_ast) const {
    if (!func_ast) return false;
    if (func_ast->type == ESHKOL_OP && func_ast->operation.op == ESHKOL_LAMBDA_OP)
        return func_ast->operation.lambda_op.is_variadic != 0;
    if (func_ast->type == ESHKOL_VAR && func_ast->variable.id && variadic_lookup_callback_)
        return variadic_lookup_callback_(func_ast->variable.id, callback_context_);
    return false;
}

llvm::Value* AutodiffCodegen::resolveDifferentiandClosure(const eshkol_ast_t* func_ast,
                                                          const char* what) {
    using namespace llvm;
    if (!func_ast) return nullptr;
    if (!codegen_ast_callback_) {
        eshkol_error("%s: expression codegen callback not set", what);
        return nullptr;
    }

    Value* v = codegen_ast_callback_(func_ast, callback_context_);
    if (!v) {
        eshkol_error("%s: failed to evaluate the function expression", what);
        return nullptr;
    }

    // Already a tagged value (the common case: variable reference, function
    // parameter, nested AD form, call result).
    if (v->getType() == ctx_.taggedValueType()) return v;

    // A pointer means storage holding a tagged value (global / alloca / by-ref
    // capture slot). One load reaches the value regardless of which of those
    // it is — the distinction the old whitelist was trying to draw.
    if (v->getType()->isPointerTy() && !isa<Function>(v)) {
        return ctx_.builder().CreateLoad(ctx_.taggedValueType(), v);
    }

    // Anything else is a raw scalar/aggregate, i.e. not a callable at all.
    eshkol_error("%s: the function expression does not evaluate to a procedure", what);
    return nullptr;
}

/**
 * @brief Codegen the higher-order form `(derivative f)` (no evaluation point): synthesize and return a closure computing f' at a runtime-supplied point.
 *
 * Resolves every differentiand to a CALLABLE tagged value through
 * resolveDifferentiandClosure(). The wrapper captures that value and invokes
 * it through closure_call_callback_, including named and nested functions.
 *
 * Emits a fresh `derivative_runtime_<n>` function whose body seeds THIS
 * perturbation level via seedForwardAndPush(), calls the original function,
 * and extracts this level's derivative component via popAndExtractForward().
 * Using the shared runtime-perturbation-level machinery (rather than a
 * hardcoded single-level dual) is what makes the returned closure
 * dual-TRANSPARENT: differentiating it again nests exactly, so the curried
 * spelling `(derivative (derivative f))` agrees with `derivative-n` and with
 * the nested-lambda spelling. Threads through the original function's captures
 * (looked up via the symbol tables / REPL registries) into a freshly-allocated
 * closure wrapping the derivative function, so the returned closure captures
 * the same environment as `f`.
 *
 * @param op the derivative operation AST node (function only, point == null).
 * @return a CALLABLE tagged value wrapping the derivative closure, or nullptr on resolution failure.
 */
llvm::Value* AutodiffCodegen::derivativeHigherOrder(const eshkol_operations_t* op) {
    using namespace llvm;

    eshkol_info("Creating higher-order derivative function (derivative f -> df)");

    // Resolve every differentiand as a value, preserving its environment.
    Value* closure_val =
        resolveDifferentiandClosure(op->derivative_op.function, "derivative");
    if (!closure_val) {
        eshkol_error("Failed to resolve function for higher-order derivative");
        return nullptr;
    }

    eshkol_debug("derivative HO: creating runtime derivative wrapper for a value differentiand");

    // Create a derivative wrapper that captures the function and calls it at runtime
    std::string deriv_func_name = "derivative_runtime_" + std::to_string(derivative_ho_counter_++);

    // Wrapper function takes: (x_tagged, captured_f_ptr)
    // captured_f_ptr is a pointer to the closure tagged_value
    std::vector<Type*> param_types = {ctx_.taggedValueType(), PointerType::getUnqual(ctx_.context())};
    FunctionType* deriv_func_type = FunctionType::get(ctx_.taggedValueType(), param_types, false);
    Function* deriv_func = Function::Create(
        deriv_func_type,
        Function::ExternalLinkage,
        deriv_func_name,
        ctx_.module()
    );

    // Save current insertion point
    BasicBlock* saved_bb = ctx_.builder().GetInsertBlock();
    BasicBlock::iterator saved_point = ctx_.builder().GetInsertPoint();

    // Create function body
    BasicBlock* entry = BasicBlock::Create(ctx_.context(), "entry", deriv_func);
    ctx_.builder().SetInsertPoint(entry);

    auto arg_it = deriv_func->arg_begin();
    Value* x_tagged = &(*arg_it);
    x_tagged->setName("x");
    ++arg_it;
    Value* captured_f_ptr = &(*arg_it);
    captured_f_ptr->setName("captured_f");

    // Load the captured function closure
    Value* f_closure = ctx_.builder().CreateLoad(ctx_.taggedValueType(), captured_f_ptr);

    // Forward-mode AD through the SHARED runtime-perturbation-level
    // machinery (ESH-0369) — the same seedForwardAndPush /
    // popAndExtractForward pair codegenDerivativeMonolith uses for
    // `(derivative f x)`.
    //
    // The predecessor here unpacked x to a raw double and seeded a fixed
    // single-level dual {x, 1, 0, 0}. That is correct only when nothing
    // outside is differentiating too: the unpackDouble DISCARDS any
    // perturbation the incoming point already carries, so the moment this
    // closure was itself differentiated the outer tangent was destroyed and
    // the second derivative came back 0. Seeding THIS level's slot instead
    // (e1 at depth 0, e2 at depth 1, ep at depth 2) and extracting THIS
    // level's coefficient makes the returned closure dual-TRANSPARENT: it
    // behaves like an ordinary differentiable function of x, so
    // `(derivative (derivative f))` nests exactly and agrees with
    // `derivative-n` and with the nested-lambda spelling.
    //
    // popAndExtractForward also handles a vector-valued (R→Rⁿ) result and
    // records an outer reverse tape's mixed linearization, so the curried
    // form inherits those behaviors rather than reimplementing them.
    Value* pert_level = nullptr;
    Value* x_seed_tagged = seedForwardAndPush(x_tagged, &pert_level);
    std::vector<Value*> call_args_ad = {x_seed_tagged};
    Value* f_ad = closure_call_callback_(f_closure, call_args_ad, "derivative-ad", callback_context_);
    Value* result_tagged = popAndExtractForward(f_ad, pert_level);
    ctx_.builder().CreateRet(result_tagged);

    // Restore insertion point
    if (saved_bb) {
        ctx_.builder().SetInsertPoint(saved_bb, saved_point);
    }

    // Register the derivative function
    (*function_table_)[deriv_func_name] = deriv_func;

    // Create closure capturing the function parameter
    Value* func_ptr_int = ctx_.builder().CreatePtrToInt(deriv_func, ctx_.int64Type());
    Value* arena_ptr = ctx_.currentArena();

    // 1 capture (the function), 1 fixed parameter (x): the call protocol
    // checks the recorded arity (SW-216).
    uint64_t packed_info = 1 | (1ULL << 32);
    Value* packed_captures = ConstantInt::get(ctx_.int64Type(), packed_info);
    Value* sexpr_ptr = ConstantInt::get(ctx_.int64Type(), 0);
    // Derivative function returns a scalar
    Value* return_type_info = ConstantInt::get(ctx_.int64Type(),
        ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_SCALAR, 1, 0));
    Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(ctx_.context()));

    // Use with_header allocator for consolidated CALLABLE type
    Value* closure_ptr = ctx_.builder().CreateCall(get_closure_alloc_func_(callback_context_),
                                             {arena_ptr, func_ptr_int, packed_captures, sexpr_ptr, return_type_info, closure_name});
    ctx_.emitConstructorAllocationCheck(closure_ptr);

    // Store captured function
    Value* env_ptr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), closure_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    Value* env_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), env_ptr_ptr);
    Value* captures_base = ctx_.builder().CreateGEP(ctx_.int8Type(), env_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    ctx_.builder().CreateStore(closure_val, captures_base);

    // Return closure as CALLABLE tagged value
    return tagged_.packPtr(closure_ptr, ESHKOL_VALUE_CALLABLE);
}



/**
 * @brief Codegen `(derivative f x)`: compute f'(x) via forward-mode (dual-number) AD, or delegate to derivativeHigherOrder when no point is given.
 *
 * Evaluates the point (preserving any outer perturbation it may already
 * carry — e.g. when this derivative is lexically nested inside another), and
 * — in Taylor-tower mode — preserves exact integer points instead of forcing
 * them to double. Seeds a fresh perturbation for this nesting level and
 * pushes the runtime perturbation-level counter (seedForwardAndPush).
 * Resolves the function to differentiate — as a compiled lambda, or (via
 * runtime dispatch through closure_call_callback_) as a function parameter,
 * captured closure, local/global variable, or REPL-registered symbol —
 * rebuilding capture arguments with the same value-vs-pointer capture-
 * convention handling used elsewhere (including the isTcoLoopAlloca guard for
 * TCO loop-carried captures). Calls the resolved function with the seeded
 * dual argument and extracts this level's derivative component via
 * popAndExtractForward, which also pops the perturbation level.
 *
 * @param op the derivative operation AST node (function and point).
 * @return the derivative result as a tagged value (scalar, dual slice, or vector), or nullptr on failure.
 */
llvm::Value* AutodiffCodegen::codegenDerivativeMonolith(const eshkol_operations_t* op) {
    using namespace llvm;
    if (!op->derivative_op.function) {
        eshkol_error("Invalid derivative operation - missing function");
        return nullptr;
    }

    // Higher-order form: (derivative f) returns a closure that computes derivatives
    if (!op->derivative_op.point) {
        return derivativeHigherOrder(op);
    }

    eshkol_info("Computing derivative using forward-mode AD (dual numbers)");

    // ESH-0070: perturbation level is now a RUNTIME counter (see
    // seedForwardAndPush / popAndExtractForward). pert_level holds this
    // derivative's pre-push level, set by seedForwardAndPush below and consumed
    // by popAndExtractForward at every return. This works whether the inner
    // derivative is lexically nested OR reached through a function call.
    Value* pert_level = nullptr;

    // Evaluate the point. When this derivative is lexically NESTED inside
    // another and the inner evaluation point depends on the outer variable
    // (e.g. (derivative (lambda (x) (derivative (lambda (y) ...) x)) 2.0)),
    // `point_raw` is itself a dual number carrying the OUTER perturbation. We
    // MUST preserve that — the old code stripped it via unpackDouble, which is
    // exactly the perturbation-confusion bug.
    Value* point_tagged;
    if (exactTierPrecomputedPoint_) {
        // ESH-0394 (runtime-property redesign): the exact tier already
        // evaluated this point once, to decide the route at run time, and is
        // re-entering this same pass for its exact arm. Reuse that value
        // instead of asking codegen_ast_callback_ to evaluate the point AST a
        // second time -- this is what makes ANY point expression (not just
        // ones a static whitelist can prove pure) safe to route through the
        // exact tier. See tryExactTowerRoute() and the field's doc comment.
        point_tagged = exactTierPrecomputedPoint_;
        exactTierPrecomputedPoint_ = nullptr;
    } else {
        Value* point_raw = codegen_ast_callback_(op->derivative_op.point, callback_context_);
        if (!point_raw) {
            eshkol_error("Failed to evaluate derivative point");
            return nullptr;
        }
        if (point_raw->getType()->isIntegerTy()) {
            if (adTowerMode_ != TowerMode::NONE) {
                // ESH-0191 (P6): Taylor-tower mode (derivative-n / taylor) --
                // preserve exactness. An integer point is EXACT by R7RS
                // convention; SIToFP-ing it to double here (the order<=2 jet
                // path's behavior, UNCHANGED below) would silently defeat exact-
                // coefficient contagion (design section 9) before it ever
                // reaches eshkol_taylor_seed_tagged. The order<=2 jet path never
                // sets adTowerMode_, so this branch cannot affect it.
                llvm::Value* i64v = point_raw->getType()->isIntegerTy(64)
                    ? point_raw
                    : ctx_.builder().CreateSExtOrTrunc(point_raw, ctx_.int64Type());
                point_tagged = tagged_.packInt64(i64v, /*is_exact=*/true);
            } else {
                point_tagged = tagged_.packDouble(ctx_.builder().CreateSIToFP(point_raw, ctx_.doubleType()));
            }
        } else if (point_raw->getType()->isDoubleTy()) {
            point_tagged = tagged_.packDouble(point_raw);
        } else if (point_raw->getType() == ctx_.taggedValueType()) {
            point_tagged = point_raw;
        } else {
            eshkol_error("derivative point must be numeric (int64 or double)");
            return nullptr;
        }
    }

    // Seed a fresh perturbation in THIS level's slot (preserving any the point
    // already carries) and PUSH the runtime perturbation level so the callee
    // body — and any derivative/gradient reached through it — tags the NEXT slot.
    Value* x_dual_tagged = seedForwardAndPush(point_tagged, &pert_level);

    // Get the function to differentiate.
    Value* func = resolve_lambda_callback_(op->derivative_op.function, 0, callback_context_);

    // RUNTIME FUNCTION PARAMETER FIX: If resolveLambdaFunction returns nullptr,
    // check if this is a function parameter (runtime closure) and use codegenClosureCall
    if (!func) {
        const eshkol_ast_t* func_ast = op->derivative_op.function;
        if (func_ast && func_ast->type == ESHKOL_VAR) {
            std::string func_name = func_ast->variable.id;
            eshkol_debug("derivative: trying runtime function parameter '%s'", func_name.c_str());

            // Check if this is a function parameter or captured value
            Value* var_value = nullptr;
            auto local_it = symbol_table_->find(func_name);
            if (local_it != symbol_table_->end()) {
                var_value = local_it->second;
            } else {
                auto global_it = global_symbol_table_->find(func_name);
                if (global_it != global_symbol_table_->end()) {
                    var_value = global_it->second;
                }
            }

            // REPL MODE FIX: Check *repl_symbol_addresses_ for functions defined in REPL
            if (!var_value && (repl_mode_enabled_ && *repl_mode_enabled_)) {
                std::lock_guard<std::mutex> lock(*repl_mutex_);
                auto repl_it = repl_symbol_addresses_->find(func_name);
                if (repl_it != repl_symbol_addresses_->end()) {
                    eshkol_debug("derivative: found '%s' in REPL symbol addresses", func_name.c_str());
                    // Create external declaration for the global variable
                    GlobalVariable* global_var = ctx_.module().getGlobalVariable(func_name);
                    if (!global_var) {
                        global_var = new GlobalVariable(
                            ctx_.module(),
                            ctx_.taggedValueType(),
                            false,
                            GlobalValue::ExternalLinkage,
                            nullptr,
                            func_name
                        );
                    }
                    var_value = global_var;
                }
            }

            if (var_value) {
                // Check if it's a function parameter (Argument) with tagged_value type
                // Also check isStructTy() as a fallback for ctx_.taggedValueType() matching
                if (isa<Argument>(var_value) && (var_value->getType() == ctx_.taggedValueType() || var_value->getType()->isStructTy())) {
                    eshkol_debug("derivative: using runtime dispatch for function parameter '%s'", func_name.c_str());
                    std::vector<Value*> call_args = {x_dual_tagged};
                    Value* result = closure_call_callback_(var_value, call_args, "derivative", callback_context_);

                    // Extract the derivative w.r.t. this nesting level's
                    // perturbation slot (scalar at depth 0, a dual slice when
                    // nested so an enclosing derivative can read it).
                    return popAndExtractForward(result, pert_level);
                }
                // Check if it's a pointer to closure (mutable capture)
                if (isa<Argument>(var_value) && var_value->getType()->isPointerTy()) {
                    eshkol_debug("derivative: using runtime dispatch for captured function '%s'", func_name.c_str());
                    Value* loaded_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                    std::vector<Value*> call_args = {x_dual_tagged};
                    Value* result = closure_call_callback_(loaded_val, call_args, "derivative", callback_context_);

                    // Extract the derivative w.r.t. this nesting level's
                    // perturbation slot (scalar at depth 0, a dual slice when
                    // nested so an enclosing derivative can read it).
                    return popAndExtractForward(result, pert_level);
                }
                // Check if it's an AllocaInst (local variable holding a closure)
                if (isa<AllocaInst>(var_value) && var_value->getType()->isPointerTy()) {
                    AllocaInst* alloca = cast<AllocaInst>(var_value);
                    if (alloca->getAllocatedType() == ctx_.taggedValueType()) {
                        eshkol_debug("derivative: using runtime dispatch for local function '%s'", func_name.c_str());
                        Value* loaded_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                        std::vector<Value*> call_args = {x_dual_tagged};
                        Value* result = closure_call_callback_(loaded_val, call_args, "derivative", callback_context_);

                        return popAndExtractForward(result, pert_level);
                    }
                }
                // Check if it's a LoadInst (already loaded closure value)
                if (isa<LoadInst>(var_value) && var_value->getType() == ctx_.taggedValueType()) {
                    eshkol_debug("derivative: using runtime dispatch for loaded function '%s'", func_name.c_str());
                    std::vector<Value*> call_args = {x_dual_tagged};
                    Value* result = closure_call_callback_(var_value, call_args, "derivative", callback_context_);

                    // Extract the derivative w.r.t. this nesting level's
                    // perturbation slot (scalar at depth 0, a dual slice when
                    // nested so an enclosing derivative can read it).
                    return popAndExtractForward(result, pert_level);
                }
                // Check if it's a GlobalVariable (letrec captured function)
                if (isa<GlobalVariable>(var_value)) {
                    eshkol_debug("derivative: using runtime dispatch for global function '%s'", func_name.c_str());
                    GlobalVariable* global = cast<GlobalVariable>(var_value);
                    Value* loaded_val = ctx_.builder().CreateLoad(global->getValueType(), var_value);
                    std::vector<Value*> call_args = {x_dual_tagged};
                    Value* result = closure_call_callback_(loaded_val, call_args, "derivative", callback_context_);

                    // Extract the derivative w.r.t. this nesting level's
                    // perturbation slot (scalar at depth 0, a dual slice when
                    // nested so an enclosing derivative can read it).
                    return popAndExtractForward(result, pert_level);
                }
            }
        }
        // GENERAL-EXPRESSION FALLBACK: `func_ast` is not a NAME
        // resolve_lambda_callback_ or the symbol-table lookups above know how
        // to look up -- most commonly because it is not a name at all, but a
        // function-call expression like `(mk 3)` that COMPUTES a closure
        // (also reached by an `if`/`let`/`cond`/... that yields one, or a VAR
        // absent from every table tried above). Every other position that
        // accepts "any expression that evaluates to a procedure" (funcall,
        // map, apply, ...) simply evaluates the expression and dispatches on
        // the runtime value; make the differentiand argument do the same
        // instead of requiring it be a bare lambda or a pre-bound variable.
        if (func_ast && codegen_ast_callback_) {
            eshkol_debug("derivative: evaluating function argument as a general expression");
            Value* computed = codegen_ast_callback_(func_ast, callback_context_);
            if (computed && computed->getType() == ctx_.taggedValueType()) {
                std::vector<Value*> call_args = {x_dual_tagged};
                Value* result = closure_call_callback_(computed, call_args, "derivative", callback_context_);

                // Extract the derivative w.r.t. this nesting level's
                // perturbation slot (scalar at depth 0, a dual slice when
                // nested so an enclosing derivative can read it).
                return popAndExtractForward(result, pert_level);
            }
        }
        eshkol_error("Failed to resolve function for derivative");
        return nullptr;
    }

    Function* func_ptr = dyn_cast<Function>(func);
    if (!func_ptr) {
        eshkol_error("derivative operator requires a function");
        return nullptr;
    }

    // Build arguments for derivative lambda call
    std::vector<Value*> deriv_call_args = {x_dual_tagged};

    // A procedure that does not take exactly one argument cannot be called
    // directly with the one seeded point (its signature would not match).
    // Call it through its closure instead: the ordinary procedure-call path
    // reports the arity mismatch at run time, exactly as calling it with one
    // argument anywhere else would. Reached, for example, by the exact-point
    // arm of `gradient` on a two-parameter procedure, which only runs when the
    // point is a scalar.
    if (adResolveValueArity(func_ptr, 0) != 1 && closure_call_callback_ &&
        codegen_ast_callback_) {
        Value* closure_val = codegen_ast_callback_(op->derivative_op.function, callback_context_);
        if (closure_val && closure_val->getType()->isPointerTy() && !isa<Function>(closure_val))
            closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), closure_val);
        if (closure_val && closure_val->getType() == ctx_.taggedValueType()) {
            Value* via_closure = closure_call_callback_(closure_val, deriv_call_args,
                                                        "derivative", callback_context_);
            if (via_closure) return popAndExtractForward(via_closure, pert_level);
        }
    }

    // Supply the differentiand's captured variables. See
    // appendDifferentiandCaptures: a NAMED differentiand's captures are read
    // from its closure object, never re-resolved by name at this site.
    if (!appendDifferentiandCaptures(op->derivative_op.function, func_ptr, 1,
                                     deriv_call_args, "derivative")) {
        return nullptr;
    }

    // Call function with dual number input and captures
    // The function will automatically use dual arithmetic, propagating derivatives
    Value* result_tagged = ctx_.builder().CreateCall(func_ptr, deriv_call_args);

    eshkol_debug("Derivative operator: extracting derivative component");

    // Extract the derivative w.r.t. this nesting level's perturbation slot.
    // At depth 0 this is the scalar derivative; when nested it is a dual slice
    // carrying the outer perturbation so the enclosing derivative can read it.
    // safeUnpack inside handles a non-dual scalar result (constant fn etc.).
    return popAndExtractForward(result_tagged, pert_level);
}


// Robustly determine the differentiable (value) arity of a resolved gradient
// target function. The gradient call sites below decide whether to pass the
// whole dual vector as ONE argument (vector-input functions) or to unpack N
// individual dual elements (multi-parameter functions). They originally relied
// solely on function_arity_table_, but that lookup is unreliable: a reverse-mode
// variant is regenerated on every gradient call (e.g. g-sum-sq__rv393) and its
// base key may never be registered, so the lookup returns 0/1 and a 2-arg
// function gets called with a single arg — LLVM rejects it with "Incorrect
// number of arguments passed to called function!".
//
// The concrete llvm::Function signature is the source of truth. Captures are
// appended last by resolveGradientCaptures and carry a "captured_" name prefix,
// so the leading non-capture params are exactly the differentiable value params:
//   - no captures      -> every LLVM param is a value param (use getNumParams)
//   - captures present  -> trust the arity table (which excludes captures), and
//                          fall back to the leading non-capture count if the
//                          table missed.
/**
 * @brief Resolve the true count of differentiable value parameters of an AD
 *        function, reconciling the arity table against the concrete LLVM signature.
 *
 * Captures are appended last (name prefixed "captured_"). With no captures the
 * full LLVM parameter count is the value arity; with captures the table_arity
 * (which excludes captures) is authoritative, falling back to the leading
 * non-capture parameter count only when the table is empty.
 *
 * @param func_ptr concrete LLVM function (returns table_arity unchanged if null).
 * @param table_arity arity from the AD arity table (excludes captures).
 * @return the number of leading differentiable value parameters.
 */
/* A synthetic procedure whose trailing parameters are capture cells (a
 * named-let loop) declares its user arity on the function itself. */
bool adDeclaredUserArity(const llvm::Function* func_ptr, uint64_t& arity) {
    if (!func_ptr || !func_ptr->hasFnAttribute("eshkol.user-arity")) return false;
    llvm::StringRef v = func_ptr->getFnAttribute("eshkol.user-arity").getValueAsString();
    unsigned long long n = 0;
    if (v.getAsInteger(10, n)) return false;
    arity = n;
    return true;
}

uint64_t adResolveValueArity(llvm::Function* func_ptr, uint64_t table_arity) {
    if (!func_ptr) return table_arity;
    uint64_t declared = 0;
    if (adDeclaredUserArity(func_ptr, declared)) return declared;
    uint64_t leading_non_capture = 0;
    bool saw_capture = false;
    for (auto& arg : func_ptr->args()) {
        if (std::string(arg.getName()).rfind("captured_", 0) == 0) { saw_capture = true; break; }
        ++leading_non_capture;
    }
    if (!saw_capture) {
        // No captures: every LLVM parameter is a differentiable value parameter.
        return func_ptr->getFunctionType()->getNumParams();
    }
    // Captures present: the arity table excludes captures and is authoritative;
    // fall back to the leading non-capture param count only when it missed.
    return table_arity ? table_arity : leading_non_capture;
}

// ESH-0070: is `name` a TENSOR-VALUED builtin — one whose computation flows
// values through a tensor (so a scalar forward-mode dual seeded on the input
// cannot carry its perturbation through it; only the reverse-mode tape can)?
// Deliberately EXCLUDES scalar activations/elementwise math (relu/sigmoid/gelu/
// exp/log/…): those have exact forward-mode duals and frequently appear inside
// nested gradients, so they must keep the forward path.
/**
 * @brief Is `cname` a TENSOR-VALUED builtin — one whose computation flows through a tensor, so a scalar forward-mode dual cannot carry its perturbation (only the reverse-mode tape can)?
 *
 * Deliberately excludes scalar elementwise activations/math (relu, sigmoid,
 * gelu, exp, log, ...), which have exact forward-mode duals and must keep the
 * forward path even when nested inside a gradient.
 *
 * @param cname candidate builtin name (may be null).
 * @return true iff the name matches a known tensor-valued builtin (tensor-*, gpu-*, matmul, conv*d, softmax, norm/pooling/attention/embedding ops, tensor loss functions, etc).
 */
bool adIsTensorValuedBuiltin(const char* cname) {
    if (!cname) return false;
    std::string n(cname);
    if (n.rfind("tensor", 0) == 0) return true;   // tensor-*, tensor
    if (n.rfind("gpu-", 0) == 0) return true;      // gpu-matmul / gpu-softmax / …
    static const std::unordered_set<std::string> tset = {
        "batch-norm", "layer-norm", "make-tensor",
        "conv1d", "conv2d", "conv3d", "matmul", "batch-matmul",
        "max-pool2d", "avg-pool2d", "multi-head-attention", "scaled-dot-attention",
        "embedding", "rotary-embedding", "flatten", "reshape", "softmax",
        "cross-entropy-loss", "binary-cross-entropy-loss",
        "contrastive-loss", "cosine-embedding-loss"
    };
    return tset.count(n) != 0;
}

// Tensor builtins that only construct a tensor or read its elements or shape.
// They move a value between representations without computing on it, so any
// derivative carrier -- including a Taylor tower -- passes through them whole
// (ADR-0020 amendment 2). Every other tensor builtin is a KERNEL with a first-
// order f64 jet rule at most. `tensor-ref` is an element read in both its
// flat-index and full-index forms.
static bool adIsTensorRepresentationMove(const char* cname) {
    if (!cname) return false;
    static const std::unordered_set<std::string> moves = {
        "tensor", "make-tensor", "tensor-ref", "tensor-shape", "tensor-length",
    };
    return moves.count(cname) != 0;
}

// ESH-0070: does this SOURCE subtree flow values through a tensor op? Scanned on
// the AST (not the emitted IR) so it is NOT confused by tensor allocations that
// an inline nested gradient's own machinery emits. Mirrors astSetsVar's
// recursion; `default: return false` keeps unhandled ops on the forward path
// (correct for scalar code, and the reverse path is only required for genuine
// tensor pipelines).
/**
 * @brief Recursively scan a SOURCE AST subtree for any use of a tensor operation (ESHKOL_TENSOR_OP or a call to a tensor-valued builtin).
 *
 * Scanned on the AST rather than the emitted IR so it is not confused by
 * tensor allocations an inline nested gradient's own machinery may emit.
 * Mirrors astSetsVar's recursion structure; unhandled op kinds default to
 * false (correct for scalar code — the reverse path is only required for
 * genuine tensor pipelines).
 *
 * @param ast the AST node (or cons-cell) to scan.
 * @return true iff the subtree reaches a tensor operation.
 */
// ESH-0235: when `bodies` is non-null, a call to a user-defined function is
// followed into that function's registered body AST (guarded by `visited` to
// stop recursion and a depth cap). This lets the tensor-flow test see through a
// layer of indirection — a differentiated wrapper `(lambda (z) (loss z))` whose
// tensor op lives inside the named `loss` — so its (vector …) point is
// reverse-seeded like the equivalent #(…)/(tensor …) point instead of silently
// zeroing on the forward-mode dual path. With `bodies` null (every pre-existing
// caller) the behaviour is exactly as before: no calls are followed.
bool adAstUsesTensorOps(
        const eshkol_ast_t* ast,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies = nullptr,
        std::unordered_set<std::string>* visited = nullptr,
        int depth = 0,
        bool kernels_only = false) {
    if (!ast) return false;
    if (ast->type == ESHKOL_CONS) {
        return adAstUsesTensorOps(ast->cons_cell.car, bodies, visited, depth, kernels_only) ||
               adAstUsesTensorOps(ast->cons_cell.cdr, bodies, visited, depth, kernels_only);
    }
    if (ast->type != ESHKOL_OP) return false;
    const eshkol_operations_t* op = &ast->operation;
    if (op->op == ESHKOL_TENSOR_OP) {
        if (!kernels_only) return true;
        // Construction is a representation move, not a kernel; its elements
        // may still apply one.
        for (uint64_t i = 0; i < op->tensor_op.total_elements; i++)
            if (adAstUsesTensorOps(&op->tensor_op.elements[i], bodies, visited, depth, kernels_only))
                return true;
        return false;
    }
    {
        enum class AstRoute { Call, Sequence, Let, Lambda, Define, OtherOperations };
        switch (eshkol::routeAstOperation(op->op,
            eshkol::AstRouteGroup<AstRoute::Call,
                ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Sequence,
                ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                ESHKOL_THE_OP
            >{}
        )) {
        case AstRoute::Call: {
            const eshkol_ast_t* f = op->call_op.func;
            // Moonlab's VQE primitive (and core.quantum.moonlab's circuit
            // expectation, the same primitive on a program handle) consumes
            // the reverse-mode AD-node tensor produced for vector inputs. Mark it as tensor-flowing so
            // (gradient (lambda (p) (vqe-energy ham p)) (vector ...)) takes
            // the reverse path rather than the forward dual-vector path.
            if (f && f->type == ESHKOL_VAR && f->variable.id &&
                (std::strcmp(f->variable.id, "vqe-energy") == 0 ||
                 std::strcmp(f->variable.id, "moonlab-expectation") == 0 ||
                 std::strcmp(f->variable.id, "vqe-energy-primitive") == 0)) return true;
            if (f && f->type == ESHKOL_VAR && adIsTensorValuedBuiltin(f->variable.id) &&
                !(kernels_only && adIsTensorRepresentationMove(f->variable.id))) return true;
            // Follow a call into a user-defined function's body (ESH-0235).
            if (bodies && visited && depth < 8 && f && f->type == ESHKOL_VAR &&
                !visited->count(f->variable.id)) {
                auto it = bodies->find(f->variable.id);
                if (it != bodies->end()) {
                    visited->insert(f->variable.id);
                    if (adAstUsesTensorOps(it->second, bodies, visited, depth + 1, kernels_only)) return true;
                }
            }
            if (f && adAstUsesTensorOps(f, bodies, visited, depth, kernels_only)) return true;
            for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                if (adAstUsesTensorOps(&op->call_op.variables[i], bodies, visited, depth, kernels_only)) return true;
            return false;
        }
        case AstRoute::Sequence:
            for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++)
                if (adAstUsesTensorOps(&op->sequence_op.expressions[i], bodies, visited, depth, kernels_only)) return true;
            return false;
        case AstRoute::Let: {
            for (uint64_t i = 0; i < op->let_op.num_bindings; i++)
                if (adAstUsesTensorOps(&op->let_op.bindings[i], bodies, visited, depth, kernels_only)) return true;
            return adAstUsesTensorOps(op->let_op.body, bodies, visited, depth, kernels_only);
        }
        case AstRoute::Lambda:
            return adAstUsesTensorOps(op->lambda_op.body, bodies, visited, depth, kernels_only);
        case AstRoute::Define:
            return adAstUsesTensorOps(op->define_op.value, bodies, visited, depth, kernels_only);
        case AstRoute::OtherOperations:
            return false;
    }
    }
}

// #340: named pair/list operators that route a value THROUGH a cons cell — a
// value built into a pair with `cons`/`list`… and/or read back with a
// `car`/`cdr`-family accessor. A (vector …)/(list …)-constructed differentiation
// point (HEAP_SUBTYPE_VECTOR) otherwise takes the forward-mode dual scheme-
// vector path, where a DUAL_NUMBER-tagged element stored into a cons slot is
// read back with that slot's int64/double accessor — which REJECTS the dual tag
// (arena_tagged_cons_get_int64: "non-int-storage cell (type=6)"), silently drops
// that tangent, and returns a wrong gradient (e.g. (+ (car pr) (cdr pr)) over
// (cons x (* x x)) loses the (* x x) contribution → gradient 1 instead of 7).
static bool adNameIsConsRouting(const char* n) {
    if (!n) return false;
    static const char* kPairOps[] = {
        "cons", "cons*", "list", "list*", "append",
        "car", "cdr",
        "caar", "cadr", "cdar", "cddr",
        "caaar", "caadr", "cadar", "caddr", "cdaar", "cdadr", "cddar", "cdddr",
        "cadddr", "cddddr",
        "first", "second", "third", "fourth", "fifth", "rest",
        "list-ref", "list-tail", "set-car!", "set-cdr!",
    };
    for (const char* p : kPairOps)
        if (std::strcmp(n, p) == 0) return true;
    return false;
}

// Does the differentiated body route tracked values through a cons cell (see
// adNameIsConsRouting)? If so, a (vector …)/(list …) point must be seeded on the
// REVERSE-mode tape — which carries AD-node pointers through cons cells intact
// (a #(…)/(tensor …) point already proves this), rather than the forward-mode
// dual path that drops the tangent. Detection mirrors adAstUsesTensorOps: union
// access for CALL/IF/COND, one layer of named-function indirection through
// `bodies`, and a conservative default (unhandled forms → false).
bool adAstRoutesThroughCons(
        const eshkol_ast_t* ast,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies = nullptr,
        std::unordered_set<std::string>* visited = nullptr,
        int depth = 0) {
    if (!ast) return false;
    if (ast->type == ESHKOL_CONS) {
        return adAstRoutesThroughCons(ast->cons_cell.car, bodies, visited, depth) ||
               adAstRoutesThroughCons(ast->cons_cell.cdr, bodies, visited, depth);
    }
    if (ast->type != ESHKOL_OP) return false;
    const eshkol_operations_t* op = &ast->operation;
    {
        enum class AstRoute { Call, Sequence, Let, Lambda, Define, OtherOperations };
        switch (eshkol::routeAstOperation(op->op,
            eshkol::AstRouteGroup<AstRoute::Call,
                ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Sequence,
                ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                ESHKOL_THE_OP
            >{}
        )) {
        case AstRoute::Call: {
            const eshkol_ast_t* f = op->call_op.func;
            if (f && f->type == ESHKOL_VAR && adNameIsConsRouting(f->variable.id)) return true;
            // Follow a call into a user-defined function's body (like ESH-0235).
            if (bodies && visited && depth < 8 && f && f->type == ESHKOL_VAR && f->variable.id &&
                !visited->count(f->variable.id)) {
                auto it = bodies->find(f->variable.id);
                if (it != bodies->end()) {
                    visited->insert(f->variable.id);
                    if (adAstRoutesThroughCons(it->second, bodies, visited, depth + 1)) return true;
                }
            }
            if (f && adAstRoutesThroughCons(f, bodies, visited, depth)) return true;
            for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                if (adAstRoutesThroughCons(&op->call_op.variables[i], bodies, visited, depth)) return true;
            return false;
        }
        case AstRoute::Sequence:
            for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++)
                if (adAstRoutesThroughCons(&op->sequence_op.expressions[i], bodies, visited, depth)) return true;
            return false;
        case AstRoute::Let: {
            for (uint64_t i = 0; i < op->let_op.num_bindings; i++)
                if (adAstRoutesThroughCons(&op->let_op.bindings[i], bodies, visited, depth)) return true;
            return adAstRoutesThroughCons(op->let_op.body, bodies, visited, depth);
        }
        case AstRoute::Lambda:
            return adAstRoutesThroughCons(op->lambda_op.body, bodies, visited, depth);
        case AstRoute::Define:
            return adAstRoutesThroughCons(op->define_op.value, bodies, visited, depth);
        case AstRoute::OtherOperations:
            return false;
    }
    }
}

// Elementwise arithmetic operators whose whole-tensor form the reverse-mode
// tensor tape records as AD nodes (tensor_arith_codegen.cpp's AD path handles
// exactly +,-,*,/). Applied to a whole vector these produce a tensor-shaped
// (non-scalar) result while still being differentiable in reverse mode. Only
// these are used to REROUTE a (vector …) point off the forward path — routing a
// non-AD-aware whole-tensor op (e.g. elementwise sin) to reverse would give a
// wrong gradient, so those stay on their existing path. Indexing/reduction ops
// (vector-ref, dot, sum, …) are deliberately absent — they collapse to a scalar.
static bool adIsElementwiseNumericOp(const char* n) {
    if (!n) return false;
    return (std::strcmp(n, "+") == 0 || std::strcmp(n, "-") == 0 ||
            std::strcmp(n, "*") == 0 || std::strcmp(n, "/") == 0);
}

// Does `name` (an arity-1 gradient's sole parameter, bound to the WHOLE point)
// flow through an elementwise numeric operator as a BARE operand — i.e. not
// behind vector-ref/tensor-ref? Such a use, e.g. (define (loss x) (* x x)),
// keeps the value vector-shaped, so the loss returns a TENSOR rather than a
// scalar. gradient() must then differentiate it in REVERSE mode over the taped
// point: the forward-mode dual scheme-vector path reads only the primal of each
// tensor element and drops the tangent (a silent all-zero gradient). Scanned on
// the SOURCE AST; conservative (unhandled forms default to false, keeping the
// existing forward path). Mirrors adAstUsesTensorOps' union access for
// CALL/IF/COND.
static bool adNameFlowsWholeThroughArith(
        const eshkol_ast_t* ast, const char* name, int depth = 0) {
    if (!ast || !name || depth > 32) return false;
    if (ast->type == ESHKOL_CONS) {
        return adNameFlowsWholeThroughArith(ast->cons_cell.car, name, depth) ||
               adNameFlowsWholeThroughArith(ast->cons_cell.cdr, name, depth);
    }
    if (ast->type != ESHKOL_OP) return false;
    const eshkol_operations_t* op = &ast->operation;
    {
        enum class AstRoute { Call, Sequence, Let, Lambda, Define, OtherOperations };
        switch (eshkol::routeAstOperation(op->op,
            eshkol::AstRouteGroup<AstRoute::Call,
                ESHKOL_CALL_OP, ESHKOL_IF_OP, ESHKOL_COND_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Sequence,
                ESHKOL_SEQUENCE_OP, ESHKOL_AND_OP, ESHKOL_OR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Let,
                ESHKOL_LET_OP, ESHKOL_LET_STAR_OP, ESHKOL_LETREC_OP, ESHKOL_LETREC_STAR_OP
            >{},
            eshkol::AstRouteGroup<AstRoute::Lambda, ESHKOL_LAMBDA_OP>{},
            eshkol::AstRouteGroup<AstRoute::Define, ESHKOL_DEFINE_OP>{},
            eshkol::AstRouteGroup<AstRoute::OtherOperations,
                ESHKOL_INVALID_OP, ESHKOL_COMPOSE_OP, ESHKOL_ADD_OP, ESHKOL_SUB_OP,
                ESHKOL_MUL_OP, ESHKOL_DIV_OP, ESHKOL_EXTERN_OP, ESHKOL_EXTERN_VAR_OP,
                ESHKOL_CASE_OP, ESHKOL_MATCH_OP, ESHKOL_DO_OP, ESHKOL_WHEN_OP,
                ESHKOL_UNLESS_OP, ESHKOL_QUOTE_OP, ESHKOL_QUASIQUOTE_OP, ESHKOL_UNQUOTE_OP,
                ESHKOL_UNQUOTE_SPLICING_OP, ESHKOL_SET_OP, ESHKOL_DEFINE_TYPE_OP, ESHKOL_HOTT_OP, ESHKOL_IMPORT_OP,
                ESHKOL_REQUIRE_OP, ESHKOL_PROVIDE_OP, ESHKOL_WITH_REGION_OP, ESHKOL_OWNED_OP,
                ESHKOL_MOVE_OP, ESHKOL_BORROW_OP, ESHKOL_SHARED_OP, ESHKOL_WEAK_REF_OP,
                ESHKOL_TENSOR_OP, ESHKOL_DIFF_OP, ESHKOL_DERIVATIVE_OP, ESHKOL_GRADIENT_OP,
                ESHKOL_JACOBIAN_OP, ESHKOL_HESSIAN_OP, ESHKOL_DIVERGENCE_OP, ESHKOL_CURL_OP,
                ESHKOL_LAPLACIAN_OP, ESHKOL_DIRECTIONAL_DERIV_OP, ESHKOL_TAYLOR_OP, ESHKOL_DERIVATIVE_N_OP,
                ESHKOL_TYPE_ANNOTATION_OP, ESHKOL_FORALL_OP, ESHKOL_GUARD_OP, ESHKOL_RAISE_OP,
                ESHKOL_LET_VALUES_OP, ESHKOL_LET_STAR_VALUES_OP, ESHKOL_VALUES_OP, ESHKOL_CALL_WITH_VALUES_OP,
                ESHKOL_DEFINE_SYNTAX_OP, ESHKOL_LET_SYNTAX_OP, ESHKOL_LETREC_SYNTAX_OP, ESHKOL_CALL_CC_OP,
                ESHKOL_DYNAMIC_WIND_OP, ESHKOL_LOGIC_VAR_OP, ESHKOL_UNIFY_OP, ESHKOL_MAKE_SUBST_OP,
                ESHKOL_WALK_OP, ESHKOL_MAKE_FACT_OP, ESHKOL_MAKE_KB_OP, ESHKOL_KB_ASSERT_OP,
                ESHKOL_KB_QUERY_OP, ESHKOL_MAKE_FACTOR_GRAPH_OP, ESHKOL_FG_ADD_FACTOR_OP, ESHKOL_FG_INFER_OP,
                ESHKOL_FREE_ENERGY_OP, ESHKOL_EXPECTED_FREE_ENERGY_OP, ESHKOL_MAKE_WORKSPACE_OP, ESHKOL_WS_REGISTER_OP,
                ESHKOL_WS_STEP_OP, ESHKOL_FG_UPDATE_CPT_OP, ESHKOL_FG_OBSERVE_OP, ESHKOL_LOGIC_VAR_PRED_OP,
                ESHKOL_SUBSTITUTION_PRED_OP, ESHKOL_KB_PRED_OP, ESHKOL_FACT_PRED_OP, ESHKOL_FACTOR_GRAPH_PRED_OP,
                ESHKOL_WORKSPACE_PRED_OP, ESHKOL_CASE_LAMBDA_OP, ESHKOL_DEFINE_RECORD_TYPE_OP, ESHKOL_PARAMETERIZE_OP,
                ESHKOL_MAKE_PARAMETER_OP, ESHKOL_COND_EXPAND_OP, ESHKOL_INCLUDE_OP, ESHKOL_SYNTAX_ERROR_OP,
                ESHKOL_KB_QUERY_PREFIX_OP, ESHKOL_DNC_MAKE_OP, ESHKOL_DNC_CONTENT_ADDR_OP, ESHKOL_DNC_LOC_ADDR_OP,
                ESHKOL_DNC_READ_OP, ESHKOL_DNC_WRITE_OP, ESHKOL_DNC_ALLOC_WEIGHTS_OP, ESHKOL_DNC_READ_GRAD_OP,
                ESHKOL_DNC_PRED_OP, ESHKOL_SDNC_PROGRAM_OP, ESHKOL_SDNC_RUN_OP, ESHKOL_SDNC_WEIGHT_GRAD_OP,
                ESHKOL_SDNC_PARAMS_OP, ESHKOL_SDNC_SET_PARAMS_OP, ESHKOL_SDNC_IMPROVE_OP, ESHKOL_SDNC_PRED_OP,
                ESHKOL_THE_OP
            >{}
        )) {
        case AstRoute::Call: {
            const eshkol_ast_t* f = op->call_op.func;
            bool elementwise = f && f->type == ESHKOL_VAR &&
                               adIsElementwiseNumericOp(f->variable.id);
            for (uint64_t i = 0; i < op->call_op.num_vars; i++) {
                const eshkol_ast_t* arg = &op->call_op.variables[i];
                if (elementwise && arg->type == ESHKOL_VAR && arg->variable.id &&
                    std::strcmp(arg->variable.id, name) == 0)
                    return true;
                if (adNameFlowsWholeThroughArith(arg, name, depth + 1)) return true;
            }
            if (f && adNameFlowsWholeThroughArith(f, name, depth + 1)) return true;
            return false;
        }
        case AstRoute::Sequence:
            for (uint64_t i = 0; i < op->sequence_op.num_expressions; i++)
                if (adNameFlowsWholeThroughArith(&op->sequence_op.expressions[i], name, depth + 1))
                    return true;
            return false;
        case AstRoute::Let: {
            for (uint64_t i = 0; i < op->let_op.num_bindings; i++)
                if (adNameFlowsWholeThroughArith(&op->let_op.bindings[i], name, depth + 1))
                    return true;
            return adNameFlowsWholeThroughArith(op->let_op.body, name, depth + 1);
        }
        case AstRoute::Lambda:
            return adNameFlowsWholeThroughArith(op->lambda_op.body, name, depth + 1);
        case AstRoute::Define:
            return adNameFlowsWholeThroughArith(op->define_op.value, name, depth + 1);
        case AstRoute::OtherOperations:
            return false;
    }
    }
}

// Given an arity-1 function's body and sole-parameter name, does the body apply
// scalar arithmetic DIRECTLY to that whole-vector parameter (elementwise tensor
// semantics), or return it unchanged? If so a vector/tensor point must be
// differentiated in reverse mode rather than on the forward-mode dual scheme-
// vector path (which reads only the primal of each tensor element and silently
// zeros the gradient of a whole-point tensor loss).
static bool adBodyIsWholePointTensor(const eshkol_ast_t* body, const char* pname) {
    if (!body || !pname) return false;
    // Identity return: (lambda (v) v) yields the whole vector.
    if (body->type == ESHKOL_VAR && body->variable.id &&
        std::strcmp(body->variable.id, pname) == 0)
        return true;
    return adNameFlowsWholeThroughArith(body, pname);
}

// Resolve the differentiated function to an arity-1 (body, param-name) pair and
// apply adBodyIsWholePointTensor. Two AST shapes reach here: an inline lambda
// (params + body on the node) and a named function referenced by VAR — whose
// SOURCE body is stored in `bodies` (as the raw body for a function-define, or
// a lambda for a lambda-define) and whose sole-parameter name is recovered from
// the compiled LLVM signature (`fallback_param`, the first formal). `bodies`
// keys are tried both raw and via `body_key` (the __rv-stripped LLVM name).
bool adArity1WholePointTensorBody(
        const eshkol_ast_t* fn,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies,
        const std::string& body_key,
        const char* fallback_param) {
    if (!fn) return false;
    // Inline lambda: everything is on the node.
    if (fn->type == ESHKOL_OP && fn->operation.op == ESHKOL_LAMBDA_OP) {
        if (fn->operation.lambda_op.num_params != 1) return false;
        const eshkol_ast_t* p0 = &fn->operation.lambda_op.parameters[0];
        if (p0->type != ESHKOL_VAR || !p0->variable.id) return false;
        return adBodyIsWholePointTensor(fn->operation.lambda_op.body, p0->variable.id);
    }
    if (fn->type != ESHKOL_VAR || !bodies) return false;
    const eshkol_ast_t* stored = nullptr;
    auto it = bodies->find(body_key);
    if (it == bodies->end() && fn->variable.id) it = bodies->find(fn->variable.id);
    if (it != bodies->end()) stored = it->second;
    if (!stored) return false;
    // A lambda-define stores the lambda; a function-define stores the raw body.
    if (stored->type == ESHKOL_OP && stored->operation.op == ESHKOL_LAMBDA_OP) {
        if (stored->operation.lambda_op.num_params != 1) return false;
        const eshkol_ast_t* p0 = &stored->operation.lambda_op.parameters[0];
        if (p0->type != ESHKOL_VAR || !p0->variable.id) return false;
        return adBodyIsWholePointTensor(stored->operation.lambda_op.body, p0->variable.id);
    }
    // Raw body: the parameter name comes from the LLVM signature.
    return adBodyIsWholePointTensor(stored, fallback_param);
}

// ESH-0070: IR-level tensor check, used only when the differentiated function is
// referenced by NAME (a VAR — e.g. (gradient bn-loss 1.0)) so its source AST is
// not reachable from the gradient op. A named, single-level function's emitted
// IR contains tensor runtime calls iff it genuinely flows values through tensors
// (it has no INLINE nested-gradient machinery to contaminate the scan — that
// only happens for inline-lambda bodies, which take the AST path above).
/**
 * @brief IR-level check: does a compiled function's body call any function whose name contains "tensor"?
 *
 * Used only when the differentiated function is referenced by name (so its
 * source AST is unreachable from the gradient/derivative op); a named,
 * single-level function's emitted IR contains tensor runtime calls iff it
 * genuinely flows values through tensors, since it has no inline nested-
 * gradient machinery to contaminate the scan.
 *
 * @param func_ptr the compiled LLVM function to scan (must be a definition, not a declaration).
 * @return true iff some called function's name contains "tensor".
 */
bool adFunctionUsesTensors(llvm::Function* func_ptr) {
    if (!func_ptr || func_ptr->isDeclaration()) return false;
    for (auto& bb : *func_ptr) {
        for (auto& inst : bb) {
            auto* call = llvm::dyn_cast<llvm::CallBase>(&inst);
            if (!call) continue;
            llvm::Function* callee = call->getCalledFunction();
            if (!callee) continue;
            if (callee->getName().contains("tensor")) return true;
        }
    }
    return false;
}



/**
 * @brief Build a runtime closure implementing the higher-order form `(gradient f)`.
 *
 * Emits a new variadic wrapper function `gradient_ho_N` that, when later called
 * as `(grad-f x y z ...)` or `(grad-f point)`, normalizes its arguments (a
 * single vector/tensor/list point is expanded into spread coordinates) into a
 * header'd Scheme vector, then computes the gradient through the shared
 * exact-AD runtime-closure path (emitRuntimeClosureGradient) — the identical
 * forward-/reverse-mode machinery the direct and wrapped forms use. This makes
 * the curried form byte-identical to the two-argument `(gradient f point)`
 * form (no finite differences). TCO context is saved/disabled while building
 * the wrapper body since it has its own internal loops, and restored
 * afterward. The returned value is a CALLABLE closure over the original
 * function.
 *
 * @param op The `gradient` AST operation node, used only for
 *           `op->gradient_op.function` (the function being differentiated).
 * @return A tagged CALLABLE closure value wrapping the generated gradient
 *         function, or nullptr if the target function could not be resolved.
 */
llvm::Value* AutodiffCodegen::gradientHigherOrder(const eshkol_operations_t* op) {
    using namespace llvm;

    eshkol_info("Creating higher-order gradient function (gradient f -> grad_f)");

    // Resolve the function at compile-time if possible
    Value* func = resolve_lambda_callback_(op->gradient_op.function, 0, callback_context_);
    Value* closure_val = nullptr;

    if (!func) {
        // Runtime differentiand (ESH-0369): evaluate the function expression
        // through the ordinary expression codegen rather than gating on
        // ESHKOL_VAR and then matching the bound value's LLVM subclass. See
        // resolveDifferentiandClosure.
        closure_val = resolveDifferentiandClosure(op->gradient_op.function, "gradient");
        if (!closure_val) {
            eshkol_error("Failed to resolve function for higher-order gradient");
            return nullptr;
        }
    }

    // Create gradient wrapper function
    // This is VARIADIC: accepts args like (grad-f x y z ...) as a cons list, or
    // a single vector/tensor/list point. Computes the EXACT gradient via the
    // shared runtime-closure path (no finite differences).
    std::string grad_func_name = "gradient_ho_" + std::to_string(gradient_ho_counter_++);

    // CRITICAL: Save and disable TCO context during gradient function generation
    // The gradient function has its own internal loops that must not be confused with TCO
    auto saved_tco_ctx = static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext();
    static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext().enabled = false;
    static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext().func_name = "";
    static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext().loop_header = nullptr;

    // Function takes a rest list (variadic args packaged as cons list) + captured function
    std::vector<Type*> param_types = {ctx_.taggedValueType(), PointerType::getUnqual(ctx_.context())};
    FunctionType* grad_func_type = FunctionType::get(ctx_.taggedValueType(), param_types, false);
    Function* grad_func = Function::Create(
        grad_func_type,
        Function::ExternalLinkage,
        grad_func_name,
        ctx_.module()
    );

    BasicBlock* saved_bb = ctx_.builder().GetInsertBlock();
    BasicBlock::iterator saved_point = ctx_.builder().GetInsertPoint();

    // Create the gradient computation body
    BasicBlock* entry = BasicBlock::Create(ctx_.context(), "entry", grad_func);
    ctx_.builder().SetInsertPoint(entry);

    auto arg_it = grad_func->arg_begin();
    Value* args_list = &(*arg_it);  // First arg: rest list of arguments
    args_list->setName("args");
    ++arg_it;
    Value* captured_f_ptr = &(*arg_it);  // Captured function pointer
    captured_f_ptr->setName("captured_f");

    Value* f_closure = ctx_.builder().CreateLoad(ctx_.taggedValueType(), captured_f_ptr);

    // Get cons accessor functions - avoid struct-by-value ABI issues on ARM64
    Function* cons_get_double = (*function_table_)["arena_tagged_cons_get_double"];
    Function* cons_get_type = (*function_table_)["arena_tagged_cons_get_type"];
    Function* cons_get_ptr = (*function_table_)["arena_tagged_cons_get_ptr"];
    if (!cons_get_double || !cons_get_type || !cons_get_ptr) {
        eshkol_error("Cons accessor functions not found");
        if (saved_bb) ctx_.builder().SetInsertPoint(saved_bb, saved_point);
        return nullptr;
    }

    // First, convert the cons list to a vector and count dimensions
    // Count list length using simple loop with direct tagged_value access
    BasicBlock* count_loop = BasicBlock::Create(ctx_.context(), "count_loop", grad_func);
    BasicBlock* count_done = BasicBlock::Create(ctx_.context(), "count_done", grad_func);
    BasicBlock* count_body = BasicBlock::Create(ctx_.context(), "count_body", grad_func);

    ctx_.builder().CreateBr(count_loop);
    ctx_.builder().SetInsertPoint(count_loop);
    PHINode* count_phi = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "count");
    count_phi->addIncoming(ConstantInt::get(ctx_.int64Type(), 0), entry);
    PHINode* curr_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "curr");
    curr_phi->addIncoming(args_list, entry);

    // Check if current is null (end of list)
    Value* curr_type = tagged_.getType(curr_phi);
    Value* curr_base = tagged_.getBaseType(curr_type);
    Value* is_null = ctx_.builder().CreateICmpEQ(curr_base, ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_NULL));
    ctx_.builder().CreateCondBr(is_null, count_done, count_body);

    // Count body - increment and get cdr using separate type/ptr accessors (ARM64 ABI fix)
    ctx_.builder().SetInsertPoint(count_body);
    Value* count_next = ctx_.builder().CreateAdd(count_phi, ConstantInt::get(ctx_.int64Type(), 1));
    Value* curr_ptr = ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(curr_phi), PointerType::getUnqual(ctx_.context()));
    // Get cdr type and pointer separately, then pack into tagged_value
    Value* cdr_type = ctx_.builder().CreateCall(cons_get_type, {curr_ptr, ConstantInt::get(ctx_.int1Type(), 1)});
    Value* cdr_ptr = ctx_.builder().CreateCall(cons_get_ptr, {curr_ptr, ConstantInt::get(ctx_.int1Type(), 1)});
    Value* cdr_val = tagged_.packPtrWithFlags(cdr_ptr, cdr_type, ConstantInt::get(ctx_.int8Type(), 0));
    count_phi->addIncoming(count_next, count_body);
    curr_phi->addIncoming(cdr_val, count_body);
    ctx_.builder().CreateBr(count_loop);

    // Count done - dim_val is the number of ARGUMENTS supplied to grad-f.
    ctx_.builder().SetInsertPoint(count_done);
    Value* dim_val = count_phi;

    // Point selection:
    //   * exactly ONE argument  -> that argument IS the point, passed through
    //     unchanged. A scalar stays a scalar (so a scalar function is called
    //     with a scalar and the gradient is that scalar's derivative); a single
    //     vector/tensor/list point is handed to the callable as-is, so
    //     ((gradient f) point) matches (gradient f point).
    //   * two or more arguments -> the spread scalar coordinates are gathered
    //     into a header'd Scheme vector.
    // Either way the shared exact-AD path (emitRuntimeClosureGradient) dispatches
    // on the callable's recovered arity — no finite differences anywhere.
    BasicBlock* ho_single = BasicBlock::Create(ctx_.context(), "grad_ho_single_arg", grad_func);
    BasicBlock* ho_multi  = BasicBlock::Create(ctx_.context(), "grad_ho_multi_arg", grad_func);
    BasicBlock* ho_point_ready = BasicBlock::Create(ctx_.context(), "grad_ho_point_ready", grad_func);
    Value* is_single = ctx_.builder().CreateICmpEQ(dim_val, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateCondBr(is_single, ho_single, ho_multi);

    // Single argument: the car of the (non-null) list head IS the point.
    ctx_.builder().SetInsertPoint(ho_single);
    Value* head_cell = ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(args_list),
        PointerType::getUnqual(ctx_.context()));
    Value* single_point = ctx_.builder().CreateLoad(ctx_.taggedValueType(), head_cell);  // car at offset 0
    ctx_.builder().CreateBr(ho_point_ready);
    BasicBlock* ho_single_exit = ctx_.builder().GetInsertBlock();

    // Two-or-more (or zero) arguments: gather the spread scalars into a header'd
    // Scheme vector ([length(8)][tagged doubles], HEAP_SUBTYPE_VECTOR).
    ctx_.builder().SetInsertPoint(ho_multi);
    Value* point_arena_ptr = ctx_.currentArena();
    Value* point_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(), {point_arena_ptr, dim_val});
    ctx_.builder().CreateStore(dim_val, point_ptr);  // length at offset 0
    Value* point_elems = ctx_.builder().CreatePointerCast(
        ctx_.builder().CreateGEP(ctx_.int8Type(), point_ptr, ConstantInt::get(ctx_.int64Type(), 8)),
        ctx_.ptrType());

    // Copy list elements to vector using simple loop
    BasicBlock* copy_loop = BasicBlock::Create(ctx_.context(), "copy_loop", grad_func);
    BasicBlock* copy_done = BasicBlock::Create(ctx_.context(), "copy_done", grad_func);
    BasicBlock* copy_body = BasicBlock::Create(ctx_.context(), "copy_body", grad_func);

    ctx_.builder().CreateBr(copy_loop);
    ctx_.builder().SetInsertPoint(copy_loop);
    PHINode* copy_idx = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "copy_idx");
    copy_idx->addIncoming(ConstantInt::get(ctx_.int64Type(), 0), ho_multi);
    PHINode* copy_curr = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "copy_curr");
    copy_curr->addIncoming(args_list, ho_multi);

    Value* copy_type = tagged_.getType(copy_curr);
    Value* copy_base = tagged_.getBaseType(copy_type);
    Value* copy_is_null = ctx_.builder().CreateICmpEQ(copy_base, ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_NULL));
    ctx_.builder().CreateCondBr(copy_is_null, copy_done, copy_body);

    // Copy body - store car and advance using separate type/ptr accessors (ARM64 ABI fix)
    ctx_.builder().SetInsertPoint(copy_body);

    Value* copy_ptr = ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(copy_curr), PointerType::getUnqual(ctx_.context()));
    // Get car type and value separately, then pack into tagged_value
    ctx_.builder().CreateCall(cons_get_type, {copy_ptr, ConstantInt::get(ctx_.int1Type(), 0)});
    Value* car_double = ctx_.builder().CreateCall(cons_get_double, {copy_ptr, ConstantInt::get(ctx_.int1Type(), 0)});
    Value* car_val = tagged_.packDouble(car_double);

    Value* vec_elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), point_elems, copy_idx);
    ctx_.builder().CreateStore(car_val, vec_elem_ptr);
    Value* copy_idx_next = ctx_.builder().CreateAdd(copy_idx, ConstantInt::get(ctx_.int64Type(), 1));
    // Get cdr type and pointer separately, then pack into tagged_value
    Value* cdr_type_raw = ctx_.builder().CreateCall(cons_get_type, {copy_ptr, ConstantInt::get(ctx_.int1Type(), 1)});
    Value* cdr_ptr_raw = ctx_.builder().CreateCall(cons_get_ptr, {copy_ptr, ConstantInt::get(ctx_.int1Type(), 1)});
    Value* copy_cdr = tagged_.packPtrWithFlags(cdr_ptr_raw, cdr_type_raw, ConstantInt::get(ctx_.int8Type(), 0));
    copy_idx->addIncoming(copy_idx_next, copy_body);
    copy_curr->addIncoming(copy_cdr, copy_body);
    ctx_.builder().CreateBr(copy_loop);

    ctx_.builder().SetInsertPoint(copy_done);
    Value* vec_point = tagged_.packPtr(
        ctx_.builder().CreatePtrToInt(point_ptr, ctx_.int64Type()), ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(ho_point_ready);
    BasicBlock* ho_multi_exit = ctx_.builder().GetInsertBlock();

    // Compute the EXACT gradient through the shared runtime-closure path — the
    // identical forward-/reverse-mode machinery the direct and wrapped forms
    // use — so ((gradient f) point) is byte-identical to (gradient f point).
    ctx_.builder().SetInsertPoint(ho_point_ready);
    PHINode* point_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "grad_ho_point");
    point_phi->addIncoming(single_point, ho_single_exit);
    point_phi->addIncoming(vec_point, ho_multi_exit);
    Value* result_tensor = emitRuntimeClosureGradient(f_closure, point_phi);
    if (!result_tensor) {
        eshkol_error("higher-order gradient: exact runtime-closure gradient failed");
        if (saved_bb) ctx_.builder().SetInsertPoint(saved_bb, saved_point);
        static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext() = saved_tco_ctx;
        return nullptr;
    }
    ctx_.builder().CreateRet(result_tensor);

    // Restore insertion point
    if (saved_bb) {
        ctx_.builder().SetInsertPoint(saved_bb, saved_point);
    }

    // Restore TCO context
    static_cast<eshkol::BindingCodegen*>(binding_opaque_)->getTCOContext() = saved_tco_ctx;

    // Register the gradient function
    (*function_table_)[grad_func_name] = grad_func;
    (*nested_function_captures_)[grad_func_name] = {"f"};  // 1 capture

    // A statically resolved differentiand that closes over variables cannot be
    // wrapped as a capture-free closure below: the wrapper would call it with
    // no capture arguments and it would read its captures from garbage. Its
    // closure value already carries both the environment and the input arity
    // the exact runtime-closure gradient dispatches on, so use that.
    if (!closure_val && func) {
        if (functionHasCaptureParameters(llvm::dyn_cast<llvm::Function>(func))) {
            closure_val = resolveDifferentiandClosure(op->gradient_op.function, "gradient");
            if (!closure_val) {
                eshkol_error("Failed to resolve the closure for higher-order gradient");
                return nullptr;
            }
        }
    }

    // Create closure capturing the original function
    if (!closure_val && func) {
        // STATIC FUNCTION FIX: Create a proper closure struct for static functions
        // codegenClosureCall expects a closure struct, not a raw function pointer
        // So we wrap the static function in a 0-capture closure.
        //
        // The captured closure MUST carry the function's true input arity: the
        // shared exact-AD path (emitRuntimeClosureGradient) dispatches on it to
        // decide whether the point is passed whole (arity 1) or unpacked into N
        // scalar arguments (arity N). A 0-arity closure would send the entire
        // point as one tensor argument and misdispatch a multi-scalar loss.
        // Recover the arity exactly as the direct gradient path does: the arity
        // table keyed by the function name, reconciled against the concrete LLVM
        // signature (the source of truth).
        uint64_t static_arity = 0;
        if (auto* fp = llvm::dyn_cast<llvm::Function>(func)) {
            std::string key = fp->getName().str();
            auto rv_pos = key.rfind("__rv");
            if (rv_pos != std::string::npos && rv_pos + 4 < key.size() &&
                key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
                key.erase(rv_pos);
            }
            if (function_arity_table_) {
                auto ait = function_arity_table_->find(key);
                if (ait != function_arity_table_->end()) static_arity = ait->second;
            }
            static_arity = adResolveValueArity(fp, static_arity);
        }
        Value* static_arena = ctx_.currentArena();
        Value* static_func_ptr_int = ctx_.builder().CreatePtrToInt(func, ctx_.int64Type());
        // packed_info: 0 captures, `static_arity` fixed params, NOT variadic
        uint64_t static_packed_info = (static_arity & 0xFFFF) << 32;
        Value* static_packed = ConstantInt::get(ctx_.int64Type(), static_packed_info);
        Value* static_sexpr = ConstantInt::get(ctx_.int64Type(), 0);
        uint64_t static_return_type_info =
            ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_UNKNOWN, static_arity, 0);
        Value* static_return_type = ConstantInt::get(ctx_.int64Type(), static_return_type_info);
        Value* static_name = ConstantPointerNull::get(PointerType::getUnqual(ctx_.context()));
        Value* static_closure_ptr = ctx_.builder().CreateCall(get_closure_alloc_func_(callback_context_),
            {static_arena, static_func_ptr_int, static_packed, static_sexpr, static_return_type, static_name});
        ctx_.emitConstructorAllocationCheck(static_closure_ptr);
        closure_val = tagged_.packPtr(static_closure_ptr, ESHKOL_VALUE_CALLABLE);
    }

    Value* func_ptr_int = ctx_.builder().CreatePtrToInt(grad_func, ctx_.int64Type());
    Value* arena = ctx_.currentArena();
    // packed_info format: bits 0-31 = num_captures, bits 32-47 = fixed_params, bit 63 = is_variadic
    // We have 1 capture, 0 fixed params, and IS variadic
    uint64_t packed_info = 1 | (0ULL << 32) | (1ULL << 63);  // 1 capture, variadic
    Value* packed_captures = ConstantInt::get(ctx_.int64Type(), packed_info);
    Value* sexpr_ptr = ConstantInt::get(ctx_.int64Type(), 0);
    // Gradient returns a vector
    Value* return_type_info = ConstantInt::get(ctx_.int64Type(),
        ESHKOL_CLOSURE_RETURN_TYPE_INFO(CLOSURE_RETURN_VECTOR, 1, 0));
    Value* closure_name = ConstantPointerNull::get(PointerType::getUnqual(ctx_.context()));
    // Use with_header allocator for consolidated CALLABLE type
    Value* closure_ptr = ctx_.builder().CreateCall(get_closure_alloc_func_(callback_context_),
                                             {arena, func_ptr_int, packed_captures, sexpr_ptr, return_type_info, closure_name});
    ctx_.emitConstructorAllocationCheck(closure_ptr);

    // Store captured function in closure environment
    Value* env_ptr_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), closure_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    Value* env_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), env_ptr_ptr);
    Value* captures_base = ctx_.builder().CreateGEP(ctx_.int8Type(), env_ptr, ConstantInt::get(ctx_.int64Type(), 8));
    ctx_.builder().CreateStore(closure_val, captures_base);

    // Return closure as CALLABLE tagged value
    return tagged_.packPtr(closure_ptr, ESHKOL_VALUE_CALLABLE);
}


/**
 * @brief Compute (or build a closure for) the gradient of a function at a point.
 *
 * Dispatches on whether `op->gradient_op.point` is present: with no point this
 * is the higher-order form and delegates to gradientHigherOrder(). With a
 * point, this is by far the largest dispatcher in this file, covering several
 * strategies chosen by how the function value and the input point resolve:
 *
 *  - Runtime function parameters (an unresolved VAR naming a closure held in
 *    an Argument/GlobalVariable/AllocaInst/LoadInst) are handled via a unified
 *    resolution path that normalizes cons-list points to Scheme vectors, then
 *    picks scalar vs. vector/tensor handling.
 *  - Scalar inputs use the exact forward-mode 4-jet fast path (the same
 *    machinery as derivative()) since for a single variable the gradient IS
 *    the derivative — this avoids reverse-mode tape overhead and the
 *    degree/value-ratio reconstruction the general path needs.
 *  - Scheme-vector inputs use forward-mode AD with dual numbers, looping over
 *    each dimension and seeding/popping a forward AD context per component
 *    (also participates in nested forward-mode gradient contexts, ESH-0093/96).
 *  - Tensor inputs (or vector inputs not otherwise handled) fall back to
 *    reverse-mode AD: for each dimension i, a fresh 1024-slot tape is
 *    allocated, n AD variable nodes are created from the input, the function
 *    is called to build a computational graph, backpropagate() runs from the
 *    output node, and the gradient of variable i is read off and stored into
 *    the result vector, then the tape is reset for the next dimension.
 *  - When nested inside another AD pass, the result may itself be recorded as
 *    an AD expression node on the outer tape rather than a plain double, so
 *    gradients-of-gradients compose correctly.
 *
 * @param op The `gradient` AST operation node (`op->gradient_op.function` and
 *           `op->gradient_op.point`).
 * @return Tagged tensor/vector value holding the gradient components, a
 *         tagged AD-node value if nested inside an outer AD pass, or nullptr
 *         on failure (unresolved function, evaluation failure, etc).
 */
// Runtime diagnostic for a vector-valued gradient target. See the declaration
// in autodiff_codegen.h for the contract. Prints a message naming `jacobian`
// and aborts (fprintf + abort + unreachable); no terminator may follow.
void AutodiffCodegen::emitVectorValuedGradientError(llvm::Value* len) {
    using namespace llvm;
    FunctionType* fprintf_type = FunctionType::get(ctx_.int32Type(),
        {ctx_.ptrType(), ctx_.ptrType()}, true);
    FunctionCallee fprintf_func = ctx_.module().getOrInsertFunction("fprintf", fprintf_type);
#ifdef _WIN32
    FunctionType* stream_type = FunctionType::get(ctx_.ptrType(), {}, false);
    FunctionCallee stderr_fn = ctx_.module().getOrInsertFunction(
        runtime::stderr_stream_symbol, stream_type);
    Value* stderr_ptr = ctx_.builder().CreateCall(stderr_fn, {});
#else
#ifdef __APPLE__
    const char* stderr_sym = "__stderrp";
#else
    const char* stderr_sym = "stderr";
#endif
    GlobalVariable* stderr_var = ctx_.module().getGlobalVariable(stderr_sym);
    if (!stderr_var) {
        stderr_var = new GlobalVariable(ctx_.module(), ctx_.ptrType(), false,
            GlobalValue::ExternalLinkage, nullptr, stderr_sym);
    }
    Value* stderr_ptr = ctx_.builder().CreateLoad(ctx_.ptrType(), stderr_var);
#endif
    Value* fmt = eshkol::llvm_compat::createGlobalString(ctx_.builder(),
        "gradient: function returned a length-%lld vector; gradient is defined "
        "for scalar-valued functions (R^n -> R). Use jacobian for vector-valued "
        "functions (R^n -> R^m).\n");
    ctx_.builder().CreateCall(fprintf_func,
        {stderr_ptr, fmt, ctx_.builder().CreateZExtOrTrunc(len, ctx_.int64Type())});
    FunctionCallee abort_func = ctx_.module().getOrInsertFunction("abort",
        FunctionType::get(ctx_.voidType(), false));
    ctx_.builder().CreateCall(abort_func);
    ctx_.builder().CreateUnreachable();
}

// Shared exact-AD gradient of a runtime closure value at an already-tagged
// runtime point. See the declaration in autodiff_codegen.h for the contract.
// Extracted verbatim from the former inline body of gradient()'s runtime
// function-parameter path so gradientHigherOrder() can reuse the exact same
// machinery (retiring the finite-difference higher-order path).
llvm::Value* AutodiffCodegen::emitRuntimeClosureGradient(llvm::Value* closure_val,
                                                         llvm::Value* point_val) {
    using namespace llvm;
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

                // Get arena_allocate for Scheme vector allocation
                Function* arena_allocate_func = (*function_table_)["arena_allocate"];
                if (!arena_allocate_func) {
                    eshkol_error("arena_allocate not found for gradient");
                    return nullptr;
                }
                Value* arena_ptr = ctx_.currentArena();

                // Get tagged_value size
                uint64_t tagged_size = ctx_.module().getDataLayout().getTypeAllocSize(ctx_.taggedValueType());

                // bug-OO: normalize a cons-list point ((list …)) to a Scheme vector so the
                // vector/tensor/scalar dispatch below handles it. A raw cons cell would
                // otherwise fall through to the scalar path (n=1) → wrong gradient. Mirrors
                // the cons→svec conversion in the direct-named gradient path.
                {
                    Value* pre_base = tagged_.getBaseType(tagged_.getType(point_val));
                    Value* pre_is_heap = ctx_.builder().CreateICmpEQ(pre_base,
                        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
                    BasicBlock* pre_entry = ctx_.builder().GetInsertBlock();
                    BasicBlock* pre_check = BasicBlock::Create(ctx_.context(), "grad_pt_check_cons", current_func);
                    BasicBlock* pre_conv = BasicBlock::Create(ctx_.context(), "grad_pt_list2svec", current_func);
                    BasicBlock* pre_done = BasicBlock::Create(ctx_.context(), "grad_pt_done", current_func);
                    ctx_.builder().CreateCondBr(pre_is_heap, pre_check, pre_done);

                    ctx_.builder().SetInsertPoint(pre_check);
                    Value* pre_ptr = tagged_.unpackPtr(point_val);
                    Value* pre_hdr = ctx_.builder().CreateGEP(ctx_.int8Type(), pre_ptr, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                    Value* pre_sub = ctx_.builder().CreateLoad(ctx_.int8Type(), pre_hdr);
                    Value* pre_is_cons = ctx_.builder().CreateICmpEQ(pre_sub,
                        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
                    ctx_.builder().CreateCondBr(pre_is_cons, pre_conv, pre_done);

                    ctx_.builder().SetInsertPoint(pre_conv);
                    llvm::IRBuilder<> preEntryB(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
                    Value* pre_slot = preEntryB.CreateAlloca(ctx_.taggedValueType(), nullptr, "grad_pt_list_head");
                    ctx_.builder().CreateStore(point_val, pre_slot);
                    llvm::Function* l2s = ctx_.module().getFunction("eshkol_list_to_svec");
                    if (!l2s) {
                        llvm::FunctionType* l2s_ty = llvm::FunctionType::get(ctx_.builder().getPtrTy(),
                            {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
                        l2s = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                            "eshkol_list_to_svec", &ctx_.module());
                    }
                    Value* pre_svec = ctx_.builder().CreateCall(l2s, {arena_ptr, pre_slot});
                    Value* pre_svec_tagged = tagged_.packPtr(
                        ctx_.builder().CreatePtrToInt(pre_svec, ctx_.int64Type()), ESHKOL_VALUE_HEAP_PTR);
                    BasicBlock* pre_conv_exit = ctx_.builder().GetInsertBlock();
                    ctx_.builder().CreateBr(pre_done);

                    ctx_.builder().SetInsertPoint(pre_done);
                    PHINode* pt_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 3);
                    pt_phi->addIncoming(point_val, pre_entry);          // not heap → unchanged
                    pt_phi->addIncoming(point_val, pre_check);          // heap, not cons → unchanged
                    pt_phi->addIncoming(pre_svec_tagged, pre_conv_exit); // cons → converted svec
                    point_val = pt_phi;
                }

                AllocaInst* rt_result_slot = ctx_.builder().CreateAlloca(
                    ctx_.taggedValueType(), nullptr, "grad_rt_result");

                // ESH-0393: was an enumeration of DOUBLE/INT64/DUAL_NUMBER, which
                // sent a HEAP-tagged exact rational/bignum scalar point down the
                // collection path. One authority decides (adPointIsScalar).
                Value* rt_point_is_scalar = adPointIsScalar(point_val);

                // Recover the callable's declared input arity so the point
                // is expanded to match the function's true signature. The closure
                // struct carries its argument count in two bytes (see
                // arena_allocate_closure_with_header / codegenClosureCall). A
                // multi-parameter SCALAR loss — e.g. (loss x y), arity 2 — must
                // have its N-element vector/list point UNPACKED into N separate
                // scalar args (the forward-mode collection path below does this
                // via its arity switch). Only an arity<=1 callable legitimately
                // receives the whole point as ONE vector/tensor argument (the
                // ESH-0235 reverse-mode tensor path). Reading the arity here — in
                // the dominating entry block — lets us gate BOTH paths on it, so a
                // first-class multi-arg loss reached through a function parameter
                // is no longer mis-called with a single tensor argument (which
                // misdispatched its scalar body to tensor-sub/tensor-mul).
                Value* clo_arity_val = loadClosureArity(
                    ctx_, ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(closure_val),
                                                        ctx_.ptrType()));
                // A variadic callable takes the point spread (SW-241), never the
                // whole point as one tensor argument.
                Value* clo_variadic_rt = ctx_.builder().CreateICmpNE(
                    ctx_.builder().CreateAnd(
                        ctx_.builder().CreateLoad(ctx_.int8Type(),
                            ctx_.builder().CreateGEP(ctx_.int8Type(),
                                ctx_.builder().CreateIntToPtr(tagged_.unpackInt64(closure_val), ctx_.ptrType()),
                                ConstantInt::get(ctx_.int64Type(), 34))),
                        ConstantInt::get(ctx_.int8Type(), CLOSURE_FLAG_VARIADIC)),
                    ConstantInt::get(ctx_.int8Type(), 0));
                Value* clo_arity_le1 = ctx_.builder().CreateAnd(
                    ctx_.builder().CreateICmpULE(clo_arity_val, ConstantInt::get(ctx_.int64Type(), 1)),
                    ctx_.builder().CreateNot(clo_variadic_rt));

                BasicBlock* grad_rt_scalar_fwd = BasicBlock::Create(
                    ctx_.context(), "grad_rt_scalar_fwd", current_func);
                BasicBlock* grad_rt_collection = BasicBlock::Create(
                    ctx_.context(), "grad_rt_collection", current_func);
                BasicBlock* grad_rt_done = BasicBlock::Create(
                    ctx_.context(), "grad_rt_done", current_func);

                // ADR-0057: a whole-point closure at a collection point inside a
                // live pass (or at a point carrying a carrier) is forward
                // columns, exactly like the statically resolved gradient.
                {
                    BasicBlock* rt_fc_bb = BasicBlock::Create(
                        ctx_.context(), "grad_rt_fwd_columns", current_func);
                    BasicBlock* rt_fc_skip = BasicBlock::Create(
                        ctx_.context(), "grad_rt_not_live", current_func);
                    Value* rt_fc_live = ctx_.builder().CreateAnd(
                        ctx_.builder().CreateAnd(emitPassLiveAt(point_val),
                                                 ctx_.builder().CreateNot(rt_point_is_scalar)),
                        clo_arity_le1);
                    ctx_.builder().CreateCondBr(rt_fc_live, rt_fc_bb, rt_fc_skip);
                    ctx_.builder().SetInsertPoint(rt_fc_bb);
                    Value* rt_fc_res = emitForwardColumnGradient(nullptr, closure_val, nullptr,
                                                                 /*arity=*/1, point_val);
                    ctx_.builder().CreateStore(rt_fc_res, rt_result_slot);
                    ctx_.builder().CreateBr(grad_rt_done);
                    ctx_.builder().SetInsertPoint(rt_fc_skip);
                }

                // ESH-0212 (defect 1): first-class tensor gradient. A runtime
                // function value — one bound to a variable, passed as a
                // parameter, or reached through a wrapper — arrives here with no
                // compile-time Function*, so the code below differentiates it
                // with forward-mode dual numbers. That is correct for scalar and
                // scalar-vector points, but tensor ops do NOT carry dual numbers
                // through their elements, so a TENSOR point silently collapsed to
                // a zero gradient (#(0 0 0 0)). Reverse mode does carry the
                // signal: seed each input element as an AD variable, call the
                // closure once in AD mode, backpropagate, and read each
                // variable's gradient — exactly what the literal-lambda path does
                // for a statically known function, but dispatched through the
                // runtime closure so it works for any first-class loss.
                {
                    auto& b = ctx_.builder();
                    Value* rvt_base = tagged_.getBaseType(tagged_.getType(point_val));
                    Value* rvt_is_heap = b.CreateICmpEQ(rvt_base,
                        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
                    BasicBlock* rvt_check = BasicBlock::Create(ctx_.context(), "grad_rt_rev_check", current_func);
                    BasicBlock* rvt_reverse = BasicBlock::Create(ctx_.context(), "grad_rt_rev", current_func);
                    BasicBlock* rvt_not_tensor = BasicBlock::Create(ctx_.context(), "grad_rt_rev_skip", current_func);
                    b.CreateCondBr(rvt_is_heap, rvt_check, rvt_not_tensor);

                    b.SetInsertPoint(rvt_check);
                    Value* rvt_hp = tagged_.unpackPtr(point_val);
                    Value* rvt_hdr = b.CreateGEP(ctx_.int8Type(), rvt_hp, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                    Value* rvt_sub = b.CreateLoad(ctx_.int8Type(), rvt_hdr);
                    Value* rvt_is_tensor = b.CreateICmpEQ(rvt_sub,
                        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TENSOR));
                    // ESH-0235: a (vector …)-constructed point must be reverse-
                    // seeded exactly like a #(…)/(tensor …) point. Accept the
                    // HEAP_SUBTYPE_VECTOR subtype too and convert it to a 1-D
                    // plain-double tensor below, so the identical tape machinery
                    // seeds each element as an AD variable. Without this a
                    // first-class / wrapper loss at a (vector …) point falls to
                    // the forward-mode dual path, which drops the tangent through
                    // a tensor op and returns a silent all-zero gradient.
                    Value* rvt_is_vec = b.CreateICmpEQ(rvt_sub,
                        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
                    // Only take the single-argument reverse-mode tensor path
                    // when the callable actually accepts the whole point as ONE
                    // argument (arity <= 1). A multi-parameter scalar loss (arity
                    // >= 2) must instead fall through to the forward-mode
                    // collection path, whose arity switch unpacks the point into N
                    // separate scalar args. Without this gate ESH-0235 captured
                    // every vector/list/tensor point and called an arity-N loss
                    // with a single tensor, misdispatching its scalar arithmetic.
                    Value* rvt_seedable = b.CreateAnd(
                        b.CreateOr(rvt_is_tensor, rvt_is_vec), clo_arity_le1);
                    llvm::StructType* rvt_tt = ctx_.tensorType();
                    BasicBlock* rvt_norm_vec = BasicBlock::Create(ctx_.context(), "grad_rt_rev_norm_vec", current_func);
                    BasicBlock* rvt_norm_ten = BasicBlock::Create(ctx_.context(), "grad_rt_rev_norm_ten", current_func);
                    b.CreateCondBr(rvt_seedable, rvt_norm_ten, rvt_not_tensor);

                    // Tensor point: use the tensor struct pointer directly.
                    b.SetInsertPoint(rvt_norm_ten);
                    Value* rvt_ten_ptr = b.CreateIntToPtr(tagged_.unpackInt64(point_val), ctx_.ptrType());
                    b.CreateCondBr(rvt_is_vec, rvt_norm_vec, rvt_reverse);
                    BasicBlock* rvt_norm_ten_exit = b.GetInsertBlock();

                    // (vector …) point: build a 1-D plain-double tensor from the
                    // Scheme vector [len(8)][tagged elems] layout.
                    b.SetInsertPoint(rvt_norm_vec);
                    Value* rvt_vsvec = tagged_.unpackPtr(point_val);
                    Value* rvt_vn = b.CreateLoad(ctx_.int64Type(), rvt_vsvec);
                    Value* rvt_vsrc_base = b.CreateGEP(ctx_.int8Type(), rvt_vsvec, ConstantInt::get(ctx_.int64Type(), 8));
                    Value* rvt_vsrc = b.CreatePointerCast(rvt_vsrc_base, ctx_.ptrType());
                    Value* rvt_vten = b.CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});
                    Value* rvt_vdims = b.CreateCall(mem_.getArenaAllocate(), {arena_ptr, ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t))});
                    Value* rvt_vdims_t = b.CreatePointerCast(rvt_vdims, ctx_.builder().getPtrTy());
                    b.CreateStore(rvt_vn, rvt_vdims_t);
                    b.CreateStore(rvt_vdims_t, b.CreateStructGEP(rvt_tt, rvt_vten, 0));
                    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 1), b.CreateStructGEP(rvt_tt, rvt_vten, 1));
                    b.CreateStore(rvt_vn, b.CreateStructGEP(rvt_tt, rvt_vten, 3));
                    Value* rvt_vdst_raw = b.CreateCall(mem_.getArenaAllocate(),
                        {arena_ptr, b.CreateMul(rvt_vn, ConstantInt::get(ctx_.int64Type(), sizeof(double)))});
                    Value* rvt_vdst = b.CreatePointerCast(rvt_vdst_raw, ctx_.builder().getPtrTy());
                    b.CreateStore(rvt_vdst, b.CreateStructGEP(rvt_tt, rvt_vten, 2));
                    Value* rvt_vi = b.CreateAlloca(ctx_.int64Type(), nullptr, "rvt_vi");
                    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rvt_vi);
                    BasicBlock* rvt_vcc = BasicBlock::Create(ctx_.context(), "rvt_vconv_cond", current_func);
                    BasicBlock* rvt_vcb = BasicBlock::Create(ctx_.context(), "rvt_vconv_body", current_func);
                    BasicBlock* rvt_vce = BasicBlock::Create(ctx_.context(), "rvt_vconv_end", current_func);
                    b.CreateBr(rvt_vcc);
                    b.SetInsertPoint(rvt_vcc);
                    Value* rvt_vidx = b.CreateLoad(ctx_.int64Type(), rvt_vi);
                    b.CreateCondBr(b.CreateICmpULT(rvt_vidx, rvt_vn), rvt_vcb, rvt_vce);
                    b.SetInsertPoint(rvt_vcb);
                    Value* rvt_vsrc_ptr = b.CreateGEP(ctx_.taggedValueType(), rvt_vsrc, rvt_vidx);
                    Value* rvt_vsrc_val = b.CreateLoad(ctx_.taggedValueType(), rvt_vsrc_ptr);
                    // ESH-0393: classify the point element by its runtime tag
                    // (an exact rational/bignum element is HEAP-tagged). An
                    // element that is an enclosing reverse pass's tape node --
                    // a point COMPUTED from that pass's variables, e.g.
                    // `(g (vector (* 2.0 (vref v 0))))` -- is kept as the node
                    // pointer, the same element encoding a tensor of tape nodes
                    // uses, so the composition probe below sees it.
                    Value* rvt_vbase = tagged_.getBaseType(tagged_.getType(rvt_vsrc_val));
                    Value* rvt_vis_callable = b.CreateICmpEQ(rvt_vbase,
                        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
                    BasicBlock* rvt_vnode_chk = BasicBlock::Create(ctx_.context(), "rvt_vconv_node_check", current_func);
                    BasicBlock* rvt_vnode = BasicBlock::Create(ctx_.context(), "rvt_vconv_node", current_func);
                    BasicBlock* rvt_vnum = BasicBlock::Create(ctx_.context(), "rvt_vconv_number", current_func);
                    BasicBlock* rvt_vstore = BasicBlock::Create(ctx_.context(), "rvt_vconv_store", current_func);
                    b.CreateCondBr(rvt_vis_callable, rvt_vnode_chk, rvt_vnum);
                    b.SetInsertPoint(rvt_vnode_chk);
                    Value* rvt_vis_node = tagged_.checkCallableSubtype(rvt_vsrc_val, CALLABLE_SUBTYPE_AD_NODE);
                    b.CreateCondBr(rvt_vis_node, rvt_vnode, rvt_vnum);
                    b.SetInsertPoint(rvt_vnode);
                    Value* rvt_vnode_bits = tagged_.unpackInt64(rvt_vsrc_val);
                    BasicBlock* rvt_vnode_exit = b.GetInsertBlock();
                    b.CreateBr(rvt_vstore);
                    b.SetInsertPoint(rvt_vnum);
                    Value* rvt_vdbl = adPointToDouble(rvt_vsrc_val, "gradient");
                    Value* rvt_vnum_bits = b.CreateBitCast(rvt_vdbl, ctx_.int64Type());
                    BasicBlock* rvt_vnum_exit = b.GetInsertBlock();
                    b.CreateBr(rvt_vstore);
                    b.SetInsertPoint(rvt_vstore);
                    PHINode* rvt_vbits = b.CreatePHI(ctx_.int64Type(), 2, "rvt_vconv_bits");
                    rvt_vbits->addIncoming(rvt_vnode_bits, rvt_vnode_exit);
                    rvt_vbits->addIncoming(rvt_vnum_bits, rvt_vnum_exit);
                    b.CreateStore(rvt_vbits,
                        b.CreateGEP(ctx_.int64Type(), rvt_vdst, rvt_vidx));
                    b.CreateStore(b.CreateAdd(rvt_vidx, ConstantInt::get(ctx_.int64Type(), 1)), rvt_vi);
                    b.CreateBr(rvt_vcc);
                    b.SetInsertPoint(rvt_vce);
                    b.CreateBr(rvt_reverse);
                    BasicBlock* rvt_norm_vec_exit = b.GetInsertBlock();

                    // ---- reverse-mode tensor gradient ----
                    b.SetInsertPoint(rvt_reverse);
                    PHINode* rvt_ptr = b.CreatePHI(ctx_.ptrType(), 2, "rvt_ptr");
                    rvt_ptr->addIncoming(rvt_ten_ptr, rvt_norm_ten_exit);
                    rvt_ptr->addIncoming(rvt_vten, rvt_norm_vec_exit);
                    Value* rvt_dims = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_ptr, 0));
                    Value* rvt_ndim = b.CreateLoad(ctx_.int64Type(), b.CreateStructGEP(rvt_tt, rvt_ptr, 1));
                    Value* rvt_elems = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_ptr, 2));
                    Value* rvt_n = b.CreateLoad(ctx_.int64Type(), b.CreateStructGEP(rvt_tt, rvt_ptr, 3));

                    // ── ADR-0057: which composition is this? ──────────
                    // A tensor element slot holds either an f64 bit pattern or
                    // an `ad_node_t*`, and the ranges overlap, so the residency
                    // probe (never a raw dereference) decides whether some
                    // component is a live tape node, i.e. an ENCLOSING reverse
                    // pass handed us its variables or values computed from them
                    // (`(jacobian (gradient f) v)`, the curried Hessian,
                    // `(g (vector (* 2.0 (vref v 0))))`). Reverse-over-reverse
                    // is not representable on this tape (ad_node_t::value is one
                    // double), so the inner pass runs FORWARD -- the rvt_fov arm
                    // below -- and writes its exact local linearisation back
                    // onto the outer tape, against the components themselves.
                    // A point with no tape node takes the unchanged single-pass
                    // reverse arm.
                    llvm::AllocaInst* rvt_nested_slot;
                    llvm::AllocaInst* rvt_pi;
                    {
                        llvm::IRBuilder<> eb(&current_func->getEntryBlock(),
                                             current_func->getEntryBlock().begin());
                        rvt_nested_slot = eb.CreateAlloca(ctx_.int1Type(), nullptr, "rvt_nested");
                        rvt_pi = eb.CreateAlloca(ctx_.int64Type(), nullptr, "rvt_pi");
                    }
                    b.CreateStore(ConstantInt::get(ctx_.int1Type(), 0), rvt_nested_slot);
                    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rvt_pi);
                    BasicBlock* rvt_pc = BasicBlock::Create(ctx_.context(), "rvt_probe_cond", current_func);
                    BasicBlock* rvt_pb = BasicBlock::Create(ctx_.context(), "rvt_probe_body", current_func);
                    BasicBlock* rvt_pm = BasicBlock::Create(ctx_.context(), "rvt_probe_node", current_func);
                    BasicBlock* rvt_pn = BasicBlock::Create(ctx_.context(), "rvt_probe_next", current_func);
                    BasicBlock* rvt_pe = BasicBlock::Create(ctx_.context(), "rvt_probe_end", current_func);
                    b.CreateBr(rvt_pc);
                    b.SetInsertPoint(rvt_pc);
                    Value* rvt_pv = b.CreateLoad(ctx_.int64Type(), rvt_pi);
                    b.CreateCondBr(b.CreateICmpULT(rvt_pv, rvt_n), rvt_pb, rvt_pe);
                    b.SetInsertPoint(rvt_pb);
                    Value* rvt_pbits = b.CreateLoad(ctx_.int64Type(),
                        b.CreateGEP(ctx_.int64Type(), rvt_elems, rvt_pv));
                    b.CreateCondBr(emitAdNodeProbe(rvt_pbits, /*any type=*/-1), rvt_pm, rvt_pn);
                    b.SetInsertPoint(rvt_pm);
                    b.CreateStore(ConstantInt::get(ctx_.int1Type(), 1), rvt_nested_slot);
                    b.CreateBr(rvt_pn);
                    b.SetInsertPoint(rvt_pn);
                    b.CreateStore(b.CreateAdd(rvt_pv, ConstantInt::get(ctx_.int64Type(), 1)), rvt_pi);
                    b.CreateBr(rvt_pc);
                    b.SetInsertPoint(rvt_pe);
                    BasicBlock* rvt_fov       = BasicBlock::Create(ctx_.context(), "rvt_fwd_over_rev", current_func);
                    BasicBlock* rvt_plain     = BasicBlock::Create(ctx_.context(), "rvt_plain_reverse", current_func);
                    b.CreateCondBr(b.CreateLoad(ctx_.int1Type(), rvt_nested_slot), rvt_fov, rvt_plain);
                    b.SetInsertPoint(rvt_plain);
                    // The result is allocated outside the tape region so that
                    // releasing the tape cannot reclaim the published tensor.
                    Value* rvt_res = b.CreateCall(mem_.getArenaAllocateTensorFull(),
                        {arena_ptr, rvt_ndim, rvt_n});
                    Value* rvt_res_dims = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_res, 0));
                    Value* rvt_res_elems = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_res, 2));

                    // Fresh tape for this gradient; publish as current so
                    // createADVariable / tensor-op recording target it.
                    Value* rvt_tape = b.CreateCall(mem_.getArenaAllocateTape(),
                        {arena_ptr, ConstantInt::get(ctx_.int64Type(), 1024)});
                    Value* rvt_saved_tape = current_tape_ptr_;
                    current_tape_ptr_ = rvt_tape;
                    // Whether any reverse pass encloses this one (ADR-0057).
                    Value* rvt_outermost = b.CreateICmpEQ(
                        b.CreateLoad(ctx_.ptrType(), ctx_.currentAdTape()),
                        ConstantPointerNull::get(ctx_.ptrType()), "rvt_outermost_reverse");
                    pushTapeContext(rvt_tape);

                    // The pointer array and synthetic AD tensor are private to
                    // this pass. Allocate them in the tape child so release
                    // reclaims them along with the nodes; the published result
                    // above remains in the parent arena.
                    Value* rvt_tape_arena = b.CreateCall(mem_.getArenaTapeOwner(), {rvt_tape});

                    // Per-element AD variable node pointer array.
                    Value* rvt_nodes = b.CreateCall(arena_allocate_func,
                        {rvt_tape_arena, b.CreateMul(rvt_n, ConstantInt::get(ctx_.int64Type(), sizeof(void*)))});
                    Value* rvt_nodes_t = b.CreatePointerCast(rvt_nodes, ctx_.ptrType());

                    // AD-node tensor (same shape) passed to the closure.
                    Value* rvt_ad = b.CreateCall(mem_.getArenaAllocateTensorFull(),
                        {rvt_tape_arena, rvt_ndim, rvt_n});
                    Value* rvt_ad_dims = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_ad, 0));
                    Value* rvt_ad_elems = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_ad, 2));

                    // Copy the shape into both the AD-node tensor and the result.
                    Value* rvt_di = b.CreateAlloca(ctx_.int64Type(), nullptr, "rvt_di");
                    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rvt_di);
                    BasicBlock* rvt_dc = BasicBlock::Create(ctx_.context(), "rvt_dcopy_cond", current_func);
                    BasicBlock* rvt_db = BasicBlock::Create(ctx_.context(), "rvt_dcopy_body", current_func);
                    BasicBlock* rvt_de = BasicBlock::Create(ctx_.context(), "rvt_dcopy_end", current_func);
                    b.CreateBr(rvt_dc);
                    b.SetInsertPoint(rvt_dc);
                    Value* rvt_div = b.CreateLoad(ctx_.int64Type(), rvt_di);
                    b.CreateCondBr(b.CreateICmpULT(rvt_div, rvt_ndim), rvt_db, rvt_de);
                    b.SetInsertPoint(rvt_db);
                    Value* rvt_dv = b.CreateLoad(ctx_.int64Type(), b.CreateGEP(ctx_.int64Type(), rvt_dims, rvt_div));
                    b.CreateStore(rvt_dv, b.CreateGEP(ctx_.int64Type(), rvt_ad_dims, rvt_div));
                    b.CreateStore(rvt_dv, b.CreateGEP(ctx_.int64Type(), rvt_res_dims, rvt_div));
                    b.CreateStore(b.CreateAdd(rvt_div, ConstantInt::get(ctx_.int64Type(), 1)), rvt_di);
                    b.CreateBr(rvt_dc);
                    b.SetInsertPoint(rvt_de);

                    // Seed each element as an AD variable node.
                    Value* rvt_ji = b.CreateAlloca(ctx_.int64Type(), nullptr, "rvt_ji");
                    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rvt_ji);
                    BasicBlock* rvt_sc = BasicBlock::Create(ctx_.context(), "rvt_seed_cond", current_func);
                    BasicBlock* rvt_sb = BasicBlock::Create(ctx_.context(), "rvt_seed_body", current_func);
                    BasicBlock* rvt_se = BasicBlock::Create(ctx_.context(), "rvt_seed_end", current_func);
                    b.CreateBr(rvt_sc);
                    b.SetInsertPoint(rvt_sc);
                    Value* rvt_jv = b.CreateLoad(ctx_.int64Type(), rvt_ji);
                    b.CreateCondBr(b.CreateICmpULT(rvt_jv, rvt_n), rvt_sb, rvt_se);
                    b.SetInsertPoint(rvt_sb);
                    Value* rvt_ebits = b.CreateLoad(ctx_.int64Type(), b.CreateGEP(ctx_.int64Type(), rvt_elems, rvt_jv));
                    // ESH-0096 (ledger SW-05): this bitcast reads the component
                    // as a raw double, which is correct ONLY when the component
                    // really is one. The pre-scan above has already routed every
                    // point carrying an enclosing pass's `ad_node_t*` away from
                    // this block (to rvt_fov), so no tape
                    // pointer can reach the cast and become a subnormal ~1e-310.
                    Value* rvt_edbl = b.CreateBitCast(rvt_ebits, ctx_.doubleType());
                    Value* rvt_node = createADVariableInArena(rvt_edbl, rvt_tape_arena);
                    b.CreateStore(rvt_node, b.CreateGEP(ctx_.ptrType(), rvt_nodes_t, rvt_jv));
                    b.CreateStore(b.CreatePtrToInt(rvt_node, ctx_.int64Type()),
                        b.CreateGEP(ctx_.int64Type(), rvt_ad_elems, rvt_jv));
                    b.CreateStore(b.CreateAdd(rvt_jv, ConstantInt::get(ctx_.int64Type(), 1)), rvt_ji);
                    b.CreateBr(rvt_sc);
                    b.SetInsertPoint(rvt_se);

                    // Call the closure in AD mode with the AD-node tensor.
                    FunctionCallee rvt_mixed_count_fn = ctx_.module().getOrInsertFunction(
                        "eshkol_ad_mixed_record_count",
                        FunctionType::get(ctx_.int64Type(), {}, false));
                    Value* rvt_mixed_before = b.CreateCall(rvt_mixed_count_fn, {}, "rvt_mixed_before");
                    // ADR-0057: this primal may be retried as forward columns.
                    Value* rvt_retry_saved = emitRetryArm(ctx_, b.CreateSelect(rvt_outermost,
                        rvt_tape, ConstantPointerNull::get(ctx_.ptrType())));
                    b.CreateStore(ConstantInt::get(ctx_.int1Type(), 1), ctx_.adModeActive());
                    Value* rvt_ad_tagged = tagged_.packPtr(
                        b.CreatePtrToInt(rvt_ad, ctx_.int64Type()), ESHKOL_VALUE_HEAP_PTR);
                    Value* rvt_out = closure_call_callback_(closure_val,
                        std::vector<Value*>{rvt_ad_tagged}, "autodiff", callback_context_);
                    b.CreateStore(ConstantInt::get(ctx_.int1Type(), 0), ctx_.adModeActive());
                    popTapeContext();
                    emitRetryArm(ctx_, rvt_retry_saved);

                    if (!rvt_out) {
                        eshkol_error("gradient: failed to call runtime tensor function");
                        return nullptr;
                    }

                    // Backpropagate when the closure returned an AD node. A
                    // constant return means the loss ignores its input, so a zero
                    // gradient is the correct answer (not a dropped signal).
                    //
                    // gradient is ℝⁿ→ℝ, so the output is normally a single AD
                    // node (the scalar loss). A body that applies scalar
                    // arithmetic to the WHOLE point (e.g. (* x x)) instead returns
                    // a TENSOR of AD nodes (elementwise): a 1-element tensor is the
                    // scalar case — backprop from its sole element node → exact
                    // gradient — while a multi-element tensor is a vector-valued
                    // function (ℝⁿ→ℝᵐ) whose gradient is undefined (the Jacobian is
                    // the right object), so emit a clean diagnostic rather than
                    // silently zeroing or reading an unwritten gradient slot.
                    Value* rvt_ob = tagged_.getBaseType(tagged_.getType(rvt_out));
                    Value* rvt_is_ad = b.CreateICmpEQ(rvt_ob,
                        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
                    Value* rvt_out_is_heap = b.CreateICmpEQ(rvt_ob,
                        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
                    AllocaInst* rvt_effnode_slot = b.CreateAlloca(ctx_.ptrType(), nullptr, "rvt_effnode");
                    AllocaInst* rvt_dobwd_slot = b.CreateAlloca(ctx_.int1Type(), nullptr, "rvt_dobwd");
                    b.CreateStore(b.CreateIntToPtr(tagged_.unpackInt64(rvt_out), ctx_.ptrType()),
                        rvt_effnode_slot);
                    b.CreateStore(rvt_is_ad, rvt_dobwd_slot);

                    BasicBlock* rvt_tcheck = BasicBlock::Create(ctx_.context(), "rvt_out_tcheck", current_func);
                    BasicBlock* rvt_tlen = BasicBlock::Create(ctx_.context(), "rvt_out_tlen", current_func);
                    BasicBlock* rvt_vecval = BasicBlock::Create(ctx_.context(), "rvt_out_vecval", current_func);
                    BasicBlock* rvt_tscalar = BasicBlock::Create(ctx_.context(), "rvt_out_tscalar", current_func);
                    BasicBlock* rvt_decide = BasicBlock::Create(ctx_.context(), "rvt_out_decide", current_func);
                    BasicBlock* rvt_bwd = BasicBlock::Create(ctx_.context(), "rvt_bwd", current_func);
                    BasicBlock* rvt_nobwd = BasicBlock::Create(ctx_.context(), "rvt_nobwd", current_func);
                    BasicBlock* rvt_after = BasicBlock::Create(ctx_.context(), "rvt_after_bwd", current_func);

                    // Only inspect a heap output when it is not already a scalar AD node.
                    b.CreateCondBr(b.CreateAnd(rvt_out_is_heap, b.CreateNot(rvt_is_ad)),
                        rvt_tcheck, rvt_decide);

                    b.SetInsertPoint(rvt_tcheck);
                    Value* rvt_ohp = tagged_.unpackPtr(rvt_out);
                    Value* rvt_osub = b.CreateLoad(ctx_.int8Type(),
                        b.CreateGEP(ctx_.int8Type(), rvt_ohp, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype))));
                    Value* rvt_ois_ten = b.CreateICmpEQ(rvt_osub,
                        ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TENSOR));
                    b.CreateCondBr(rvt_ois_ten, rvt_tlen, rvt_decide);

                    b.SetInsertPoint(rvt_tlen);
                    Value* rvt_otptr = b.CreateIntToPtr(tagged_.unpackInt64(rvt_out), ctx_.ptrType());
                    Value* rvt_om = b.CreateLoad(ctx_.int64Type(), b.CreateStructGEP(rvt_tt, rvt_otptr, 3));
                    b.CreateCondBr(b.CreateICmpUGT(rvt_om, ConstantInt::get(ctx_.int64Type(), 1)),
                        rvt_vecval, rvt_tscalar);

                    // Multi-element tensor output → vector-valued → clean diagnostic.
                    b.SetInsertPoint(rvt_vecval);
                    emitVectorValuedGradientError(rvt_om);

                    // 1-element tensor output → its sole element is the scalar
                    // loss node, but only when the loss taped an AD graph through
                    // it (elementwise +,-,*,/). A non-AD-aware whole-tensor op or a
                    // constant tensor stores a plain double there; backpropagating
                    // from that bit-pattern as a pointer is the SIGSEGV. Validate
                    // (non-zero, pointer range, plausible AD node type) before
                    // using it; otherwise fall through with defaults (no backprop →
                    // zero gradient), never a crash.
                    b.SetInsertPoint(rvt_tscalar);
                    Value* rvt_oelems = b.CreateLoad(ctx_.ptrType(), b.CreateStructGEP(rvt_tt, rvt_otptr, 2));
                    Value* rvt_oe0 = b.CreateLoad(ctx_.int64Type(),
                        b.CreateGEP(ctx_.int64Type(), rvt_oelems, ConstantInt::get(ctx_.int64Type(), 0)));
                    Value* rvt_oe0_maybe = b.CreateAnd(
                        b.CreateICmpNE(rvt_oe0, ConstantInt::get(ctx_.int64Type(), 0)),
                        b.CreateICmpULT(rvt_oe0, ConstantInt::get(ctx_.int64Type(), 0x0001000000000000ULL)));
                    BasicBlock* rvt_tvalidate = BasicBlock::Create(ctx_.context(), "rvt_out_tvalidate", current_func);
                    BasicBlock* rvt_tset = BasicBlock::Create(ctx_.context(), "rvt_out_tset", current_func);
                    b.CreateCondBr(rvt_oe0_maybe, rvt_tvalidate, rvt_decide);

                    b.SetInsertPoint(rvt_tvalidate);
                    Value* rvt_oe0_ptr = b.CreateIntToPtr(rvt_oe0, ctx_.ptrType());
                    // Residency-first probe (see emitAdNodeProbe): the range
                    // test above admits every subnormal double.
                    Value* rvt_oe0_valid = emitAdNodeProbe(rvt_oe0, -1);
                    b.CreateCondBr(rvt_oe0_valid, rvt_tset, rvt_decide);

                    b.SetInsertPoint(rvt_tset);
                    b.CreateStore(rvt_oe0_ptr, rvt_effnode_slot);
                    b.CreateStore(ConstantInt::get(ctx_.int1Type(), 1), rvt_dobwd_slot);
                    b.CreateBr(rvt_decide);

                    b.SetInsertPoint(rvt_decide);
                    Value* rvt_dobwd = b.CreateLoad(ctx_.int1Type(), rvt_dobwd_slot);
                    b.CreateCondBr(rvt_dobwd, rvt_bwd, rvt_nobwd);

                    b.SetInsertPoint(rvt_bwd);
                    Value* rvt_out_node = b.CreateLoad(ctx_.ptrType(), rvt_effnode_slot);
                    backpropagate(rvt_tape, rvt_out_node);
                    ctx_.builder().CreateBr(rvt_after);

                    ctx_.builder().SetInsertPoint(rvt_nobwd);
                    ctx_.builder().CreateBr(rvt_after);

                    ctx_.builder().SetInsertPoint(rvt_after);
                    // Extract per-element gradients (0.0 where no backward ran).
                    Value* rvt_gi = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "rvt_gi");
                    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), rvt_gi);
                    BasicBlock* rvt_gc = BasicBlock::Create(ctx_.context(), "rvt_grad_cond", current_func);
                    BasicBlock* rvt_gb = BasicBlock::Create(ctx_.context(), "rvt_grad_body", current_func);
                    BasicBlock* rvt_ge = BasicBlock::Create(ctx_.context(), "rvt_grad_end", current_func);
                    ctx_.builder().CreateBr(rvt_gc);
                    ctx_.builder().SetInsertPoint(rvt_gc);
                    Value* rvt_gv = ctx_.builder().CreateLoad(ctx_.int64Type(), rvt_gi);
                    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(rvt_gv, rvt_n), rvt_gb, rvt_ge);
                    ctx_.builder().SetInsertPoint(rvt_gb);
                    Value* rvt_gnode = ctx_.builder().CreateLoad(ctx_.ptrType(),
                        ctx_.builder().CreateGEP(ctx_.ptrType(), rvt_nodes_t, rvt_gv));
                    Value* rvt_g_tagged = loadNodeGradientTagged(rvt_gnode);
                    Value* rvt_g = adPointToDouble(rvt_g_tagged, "gradient");
                    ctx_.builder().CreateStore(ctx_.builder().CreateBitCast(rvt_g, ctx_.int64Type()),
                        ctx_.builder().CreateGEP(ctx_.int64Type(), rvt_res_elems, rvt_gv));
                    ctx_.builder().CreateStore(
                        ctx_.builder().CreateAdd(rvt_gv, ConstantInt::get(ctx_.int64Type(), 1)), rvt_gi);
                    ctx_.builder().CreateBr(rvt_gc);
                    ctx_.builder().SetInsertPoint(rvt_ge);

                    // All gradients and the result tensor have been copied to
                    // parent-arena storage. Reclaim only this tape's child
                    // arena before leaving the runtime-closure path; the
                    // parent arena also contains user-visible values that may
                    // have escaped from the differentiated function.
                    ctx_.builder().CreateCall(mem_.getArenaTapeRelease(), {rvt_tape});
                    current_tape_ptr_ = rvt_saved_tape;
                    // ADR-0057: an inner forward pass ran during the primal, so
                    // its captures may be values computed from this pass's
                    // variables, which this one-pass sweep cannot link back.
                    // With no enclosing reverse pass, take the gradient as
                    // forward columns (each component a forward pass, the inner
                    // pass a level of it) instead of the sweep.
                    {
                        Value* rvt_moved = ctx_.builder().CreateICmpNE(
                            ctx_.builder().CreateCall(rvt_mixed_count_fn, {}, "rvt_mixed_after"),
                            rvt_mixed_before);
                        BasicBlock* rvt_cols = BasicBlock::Create(ctx_.context(), "grad_rt_mixed_fwd_columns", current_func);
                        BasicBlock* rvt_keep = BasicBlock::Create(ctx_.context(), "grad_rt_sweep_result", current_func);
                        ctx_.builder().CreateCondBr(ctx_.builder().CreateAnd(rvt_moved, rvt_outermost),
                                                    rvt_cols, rvt_keep);
                        ctx_.builder().SetInsertPoint(rvt_cols);
                        Value* rvt_cols_res = emitForwardColumnGradient(nullptr, closure_val, nullptr,
                                                                        /*arity=*/1, point_val);
                        ctx_.builder().CreateStore(rvt_cols_res, rt_result_slot);
                        ctx_.builder().CreateBr(grad_rt_done);
                        ctx_.builder().SetInsertPoint(rvt_keep);
                    }
                    ctx_.builder().CreateStore(tagged_.packHeapPtr(rvt_res), rt_result_slot);
                    ctx_.builder().CreateBr(grad_rt_done);

                    // ── ADR-0057: forward-over-reverse ─────────────────────
                    //
                    // Some of the point's components are the ENCLOSING reverse
                    // pass's tape nodes: its variables, or values it computed
                    // from them. The inner gradient therefore runs FORWARD --
                    // the exact composition `(hessian f point)` performs -- and
                    // records, for each output component i, its exact local
                    // linearisation against those nodes:
                    //
                    //     grad_i  ~  g_i + sum_k H[i][k] (x_k - value_k)
                    //
                    // over every component k that is a tape node. For the pair
                    // (i, k), component m of the argument is the 8-jet
                    //
                    //     x_m = value_m + [m==i]·e1 + [m==k]·ep
                    //
                    // so f's returned jet has e1 coefficient (field 1) g_i and
                    // e1·ep coefficient (field 5) H[i][k]; ep is an independent
                    // jet dimension. eshkol_ad_linear_record writes
                    // the linearisation onto the OUTER tape, with one edge per
                    // tape-node component, and the enclosing backward pass
                    // carries each edge on through whatever computed that
                    // component. Nothing depends on which variable the enclosing
                    // pass is seeding, so a point computed from its variables
                    // answers exactly like a point made of them.
                    //
                    // Cost: one forward evaluation of f per (output, tape-node
                    // component) pair -- the direct Hessian's forward-over-
                    // forward sweep. No second reverse tape is built.
                    {
                        auto& fb = ctx_.builder();
                        fb.SetInsertPoint(rvt_fov);

                        // Result tensor (same shape) that receives one node (or
                        // plain gradient double) per output component.
                        Value* fov_res = fb.CreateCall(mem_.getArenaAllocateTensorFull(),
                            {arena_ptr, rvt_ndim, rvt_n});
                        Value* fov_res_dims = fb.CreateLoad(ctx_.ptrType(),
                            fb.CreateStructGEP(rvt_tt, fov_res, 0));
                        Value* fov_res_elems = fb.CreateLoad(ctx_.ptrType(),
                            fb.CreateStructGEP(rvt_tt, fov_res, 2));

                        llvm::AllocaInst* fov_di;
                        llvm::AllocaInst* fov_i;
                        llvm::AllocaInst* fov_k;
                        {
                            llvm::IRBuilder<> eb(&current_func->getEntryBlock(),
                                                 current_func->getEntryBlock().begin());
                            fov_di = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fov_di");
                            fov_i  = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fov_i");
                            fov_k  = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fov_k");
                        }

                        // Copy the shape.
                        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), fov_di);
                        BasicBlock* fov_dc = BasicBlock::Create(ctx_.context(), "fov_dcopy_cond", current_func);
                        BasicBlock* fov_db = BasicBlock::Create(ctx_.context(), "fov_dcopy_body", current_func);
                        BasicBlock* fov_de = BasicBlock::Create(ctx_.context(), "fov_dcopy_end", current_func);
                        fb.CreateBr(fov_dc);
                        fb.SetInsertPoint(fov_dc);
                        Value* fov_div = fb.CreateLoad(ctx_.int64Type(), fov_di);
                        fb.CreateCondBr(fb.CreateICmpULT(fov_div, rvt_ndim), fov_db, fov_de);
                        fb.SetInsertPoint(fov_db);
                        fb.CreateStore(
                            fb.CreateLoad(ctx_.int64Type(), fb.CreateGEP(ctx_.int64Type(), rvt_dims, fov_div)),
                            fb.CreateGEP(ctx_.int64Type(), fov_res_dims, fov_div));
                        fb.CreateStore(fb.CreateAdd(fov_div, ConstantInt::get(ctx_.int64Type(), 1)), fov_di);
                        fb.CreateBr(fov_dc);
                        fb.SetInsertPoint(fov_de);

                        // The enclosing pass's forward level, reverse tape and
                        // AD-mode flag. The inner evaluation is PURE forward:
                        // with the tape nulled, f's arithmetic cannot record
                        // onto the outer tape (which would corrupt the enclosing
                        // pass), and maybeJetLiftTapeOperand freezes any tape
                        // node f captures into a jet instead. All three are
                        // restored before the mixed record, which must target
                        // the outer tape.
                        Value* fov_saved_level = adPertLevelLoad();
                        Value* fov_outer_tape  = fb.CreateLoad(ctx_.ptrType(), ctx_.currentAdTape());
                        Value* fov_saved_mode  = fb.CreateLoad(ctx_.int1Type(), ctx_.adModeActive());
                        Value* fov_zero_d = ConstantFP::get(ctx_.doubleType(), 0.0);
                        Value* fov_one_d  = ConstantFP::get(ctx_.doubleType(), 1.0);
                        FunctionCallee fov_linear = ctx_.module().getOrInsertFunction(
                            "eshkol_ad_linear_record",
                            FunctionType::get(ctx_.ptrType(),
                                {ctx_.ptrType(), ctx_.ptrType(), ctx_.doubleType(),
                                 ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type()},
                                false));
                        // Per output component: the tape-node components and
                        // H[i][k] against each (at most n of them).
                        Value* fov_nodes = fb.CreateCall(mem_.getArenaAllocate(),
                            {arena_ptr, fb.CreateMul(rvt_n, ConstantInt::get(ctx_.int64Type(), sizeof(void*)))});
                        Value* fov_parts = fb.CreateCall(mem_.getArenaAllocate(),
                            {arena_ptr, fb.CreateMul(rvt_n, ConstantInt::get(ctx_.int64Type(), sizeof(double)))});
                        llvm::AllocaInst* fov_m;
                        llvm::AllocaInst* fov_cnt;
                        llvm::AllocaInst* fov_g;
                        {
                            llvm::IRBuilder<> eb(&current_func->getEntryBlock(),
                                                 current_func->getEntryBlock().begin());
                            fov_m   = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fov_m");
                            fov_cnt = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fov_cnt");
                            fov_g   = eb.CreateAlloca(ctx_.doubleType(), nullptr, "fov_g");
                        }

                        // ── output-component loop: i ──
                        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), fov_i);
                        BasicBlock* fov_ic = BasicBlock::Create(ctx_.context(), "fov_i_cond", current_func);
                        BasicBlock* fov_ib = BasicBlock::Create(ctx_.context(), "fov_i_body", current_func);
                        BasicBlock* fov_ie = BasicBlock::Create(ctx_.context(), "fov_i_end", current_func);
                        fb.CreateBr(fov_ic);
                        fb.SetInsertPoint(fov_ic);
                        Value* fov_iv = fb.CreateLoad(ctx_.int64Type(), fov_i);
                        fb.CreateCondBr(fb.CreateICmpULT(fov_iv, rvt_n), fov_ib, fov_ie);
                        fb.SetInsertPoint(fov_ib);
                        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), fov_cnt);
                        fb.CreateStore(fov_zero_d, fov_g);
                        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), fov_m);

                        // ── tape-node component loop: m (the ep direction) ──
                        BasicBlock* fov_mc = BasicBlock::Create(ctx_.context(), "fov_m_cond", current_func);
                        BasicBlock* fov_mb = BasicBlock::Create(ctx_.context(), "fov_m_body", current_func);
                        BasicBlock* fov_mev = BasicBlock::Create(ctx_.context(), "fov_m_eval", current_func);
                        BasicBlock* fov_mn = BasicBlock::Create(ctx_.context(), "fov_m_next", current_func);
                        BasicBlock* fov_me = BasicBlock::Create(ctx_.context(), "fov_m_end", current_func);
                        fb.CreateBr(fov_mc);
                        fb.SetInsertPoint(fov_mc);
                        Value* fov_mv = fb.CreateLoad(ctx_.int64Type(), fov_m);
                        fb.CreateCondBr(fb.CreateICmpULT(fov_mv, rvt_n), fov_mb, fov_me);
                        fb.SetInsertPoint(fov_mb);
                        Value* fov_mbits = fb.CreateLoad(ctx_.int64Type(),
                            fb.CreateGEP(ctx_.int64Type(), rvt_elems, fov_mv));
                        fb.CreateCondBr(emitAdNodeProbe(fov_mbits, /*any type=*/-1), fov_mev, fov_mn);
                        fb.SetInsertPoint(fov_mev);

                        // Scheme vector of n seeded jets — subtype VECTOR, so
                        // f's `vector-ref` hands the tagged dual straight to the
                        // forward-mode scalar arithmetic (a raw-double tensor
                        // cannot carry a jet through its elements).
                        Value* fov_vec = fb.CreateCall(mem_.getArenaAllocateVectorWithHeader(),
                            {arena_ptr, rvt_n});
                        fb.CreateStore(rvt_n, fov_vec);          // length at offset 0
                        Value* fov_vec_elems = fb.CreatePointerCast(
                            fb.CreateGEP(ctx_.int8Type(), fov_vec, ConstantInt::get(ctx_.int64Type(), 8)),
                            ctx_.ptrType());

                        // ── fill loop: k ──
                        fb.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), fov_k);
                        BasicBlock* fov_kc  = BasicBlock::Create(ctx_.context(), "fov_k_cond", current_func);
                        BasicBlock* fov_kb  = BasicBlock::Create(ctx_.context(), "fov_k_body", current_func);
                        BasicBlock* fov_kn  = BasicBlock::Create(ctx_.context(), "fov_k_node", current_func);
                        BasicBlock* fov_kr  = BasicBlock::Create(ctx_.context(), "fov_k_raw", current_func);
                        BasicBlock* fov_km  = BasicBlock::Create(ctx_.context(), "fov_k_merge", current_func);
                        BasicBlock* fov_ke  = BasicBlock::Create(ctx_.context(), "fov_k_end", current_func);
                        fb.CreateBr(fov_kc);
                        fb.SetInsertPoint(fov_kc);
                        Value* fov_kv = fb.CreateLoad(ctx_.int64Type(), fov_k);
                        fb.CreateCondBr(fb.CreateICmpULT(fov_kv, rvt_n), fov_kb, fov_ke);

                        fb.SetInsertPoint(fov_kb);
                        Value* fov_bits = fb.CreateLoad(ctx_.int64Type(),
                            fb.CreateGEP(ctx_.int64Type(), rvt_elems, fov_kv));
                        Value* fov_is_node = emitAdNodeProbe(fov_bits, /*any type=*/-1);
                        fb.CreateCondBr(fov_is_node, fov_kn, fov_kr);

                        // Tape node: its value is the real coordinate.
                        fb.SetInsertPoint(fov_kn);
                        Value* fov_np   = fb.CreateIntToPtr(fov_bits, ctx_.ptrType());
                        Value* fov_nval = loadNodeValue(fov_np);
                        BasicBlock* fov_kn_exit = fb.GetInsertBlock();
                        fb.CreateBr(fov_km);

                        // Ordinary coordinate: a plain double.
                        fb.SetInsertPoint(fov_kr);
                        Value* fov_rval = fb.CreateBitCast(fov_bits, ctx_.doubleType());
                        BasicBlock* fov_kr_exit = fb.GetInsertBlock();
                        fb.CreateBr(fov_km);

                        fb.SetInsertPoint(fov_km);
                        PHINode* fov_val = fb.CreatePHI(ctx_.doubleType(), 2, "fov_kval");
                        fov_val->addIncoming(fov_nval, fov_kn_exit);
                        fov_val->addIncoming(fov_rval, fov_kr_exit);
                        Value* fov_e1 = fb.CreateSelect(fb.CreateICmpEQ(fov_kv, fov_iv),
                            fov_one_d, fov_zero_d);
                        Value* fov_ep = fb.CreateSelect(fb.CreateICmpEQ(fov_kv, fov_mv),
                            fov_one_d, fov_zero_d);
                        Value* fov_jet = packDualToTagged(makeDual8(ctx_,
                            fov_val, fov_e1, fov_zero_d, fov_zero_d,
                            fov_ep, fov_zero_d, fov_zero_d, fov_zero_d));
                        fb.CreateStore(fov_jet,
                            fb.CreateGEP(ctx_.taggedValueType(), fov_vec_elems, fov_kv));
                        fb.CreateStore(fb.CreateAdd(fov_kv, ConstantInt::get(ctx_.int64Type(), 1)), fov_k);
                        fb.CreateBr(fov_kc);

                        fb.SetInsertPoint(fov_ke);
                        Value* fov_vec_tagged = tagged_.packPtr(
                            fb.CreatePtrToInt(fov_vec, ctx_.int64Type()), ESHKOL_VALUE_HEAP_PTR);
                        adPertLevelStore(ConstantInt::get(ctx_.int64Type(), 1));
                        ctx_.builder().CreateStore(
                            ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())),
                            ctx_.currentAdTape());
                        ctx_.builder().CreateStore(ConstantInt::get(ctx_.int1Type(), 0), ctx_.adModeActive());
                        Value* fov_out = closure_call_callback_(closure_val,
                            std::vector<Value*>{fov_vec_tagged}, "autodiff", callback_context_);
                        if (!fov_out) {
                            eshkol_error("gradient: failed to call runtime function (forward-over-reverse)");
                            return nullptr;
                        }
                        adPertLevelStore(fov_saved_level);
                        ctx_.builder().CreateStore(fov_outer_tape, ctx_.currentAdTape());
                        ctx_.builder().CreateStore(fov_saved_mode, ctx_.adModeActive());

                        auto& fb2 = ctx_.builder();
                        Value* fov_rd = safeUnpackDualFromTagged(fov_out);
                        fb2.CreateStore(dualField(ctx_, fov_rd, 1), fov_g);   // g_i
                        Value* fov_cv = fb2.CreateLoad(ctx_.int64Type(), fov_cnt);
                        fb2.CreateStore(fb2.CreateIntToPtr(fov_mbits, ctx_.ptrType()),
                            fb2.CreateGEP(ctx_.ptrType(), fov_nodes, fov_cv));
                        fb2.CreateStore(dualField(ctx_, fov_rd, 5),           // H[i][m]
                            fb2.CreateGEP(ctx_.doubleType(), fov_parts, fov_cv));
                        fb2.CreateStore(fb2.CreateAdd(fov_cv, ConstantInt::get(ctx_.int64Type(), 1)), fov_cnt);
                        fb2.CreateBr(fov_mn);

                        fb2.SetInsertPoint(fov_mn);
                        fb2.CreateStore(fb2.CreateAdd(fb2.CreateLoad(ctx_.int64Type(), fov_m),
                                                      ConstantInt::get(ctx_.int64Type(), 1)), fov_m);
                        fb2.CreateBr(fov_mc);

                        // Exact local linearisation on the OUTER tape. Returns
                        // null when there is nothing to record (no tape, or every
                        // H[i][k] is 0, i.e. this component genuinely does not
                        // depend on the enclosing pass) -- the plain gradient
                        // double is then stored and the enclosing pass reads a
                        // true zero partial, not a dropped edge.
                        fb2.SetInsertPoint(fov_me);
                        Value* fov_gi = fb2.CreateLoad(ctx_.doubleType(), fov_g);
                        Value* fov_node = fb2.CreateCall(fov_linear,
                            {arena_ptr, fov_outer_tape, fov_gi, fov_nodes, fov_parts,
                             fb2.CreateLoad(ctx_.int64Type(), fov_cnt)});
                        Value* fov_node_ok = fb2.CreateICmpNE(fov_node,
                            ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())));
                        Value* fov_store = fb2.CreateSelect(fov_node_ok,
                            fb2.CreatePtrToInt(fov_node, ctx_.int64Type()),
                            fb2.CreateBitCast(fov_gi, ctx_.int64Type()));
                        fb2.CreateStore(fov_store,
                            fb2.CreateGEP(ctx_.int64Type(), fov_res_elems, fov_iv));
                        fb2.CreateStore(fb2.CreateAdd(fov_iv, ConstantInt::get(ctx_.int64Type(), 1)), fov_i);
                        fb2.CreateBr(fov_ic);

                        fb2.SetInsertPoint(fov_ie);
                        fb2.CreateStore(tagged_.packHeapPtr(fov_res), rt_result_slot);
                        fb2.CreateBr(grad_rt_done);
                    }

                    ctx_.builder().SetInsertPoint(rvt_not_tensor);
                }

                ctx_.builder().CreateCondBr(rt_point_is_scalar, grad_rt_scalar_fwd, grad_rt_collection);

                ctx_.builder().SetInsertPoint(grad_rt_scalar_fwd);
                Value* rt_fwd_level = nullptr;
                Value* rt_fwd_seed = seedForwardAndPush(point_val, &rt_fwd_level);
                Value* rt_fwd_call = closure_call_callback_(closure_val,
                    std::vector<Value*>{rt_fwd_seed}, "autodiff", callback_context_);
                if (!rt_fwd_call) {
                    eshkol_error("gradient: failed to call runtime scalar function");
                    return nullptr;
                }
                Value* rt_fwd_result = popAndExtractForward(rt_fwd_call, rt_fwd_level);
                ctx_.builder().CreateStore(rt_fwd_result, rt_result_slot);
                ctx_.builder().CreateBr(grad_rt_done);

                ctx_.builder().SetInsertPoint(grad_rt_collection);

                // Check input type - handle Scheme vector (HEAP_PTR with HEAP_SUBTYPE_VECTOR), tensor (TENSOR_PTR), or scalar
                // M1 Migration: Use consolidated HEAP_PTR type with subtype dispatch
                Value* input_type = tagged_.getType(point_val);
                Value* input_base = tagged_.getBaseType(input_type);

                // Check for HEAP_PTR (consolidated format)
                Value* is_heap_ptr = ctx_.builder().CreateICmpEQ(input_base,
                    ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
                // Legacy VECTOR_PTR check (for backwards compatibility during migration)
                Value* is_legacy_vec = ctx_.builder().CreateICmpEQ(input_base,
                    ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
                Value* is_tensor = ctx_.builder().CreateICmpEQ(input_base,
                    ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

                BasicBlock* heap_ptr_dispatch = BasicBlock::Create(ctx_.context(), "grad_rt_heap_dispatch", current_func);
                BasicBlock* heap_check_tensor = BasicBlock::Create(ctx_.context(), "grad_rt_heap_check_tensor", current_func);
                BasicBlock* scheme_vec_path = BasicBlock::Create(ctx_.context(), "grad_rt_svec", current_func);
                BasicBlock* tensor_path = BasicBlock::Create(ctx_.context(), "grad_rt_tensor", current_func);
                BasicBlock* scalar_path = BasicBlock::Create(ctx_.context(), "grad_rt_scalar", current_func);
                BasicBlock* check_legacy_vec = BasicBlock::Create(ctx_.context(), "grad_rt_check_legacy", current_func);
                BasicBlock* check_tensor = BasicBlock::Create(ctx_.context(), "grad_rt_check_tensor", current_func);
                BasicBlock* grad_rt_compute = BasicBlock::Create(ctx_.context(), "grad_rt_compute", current_func);

                // First check for HEAP_PTR (new consolidated format)
                ctx_.builder().CreateCondBr(is_heap_ptr, heap_ptr_dispatch, check_legacy_vec);

                // HEAP_PTR dispatch - read subtype from header and route accordingly
                ctx_.builder().SetInsertPoint(heap_ptr_dispatch);
                Value* heap_ptr_val = tagged_.unpackPtr(point_val);
                Value* header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), heap_ptr_val, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
                Value* subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), header_ptr);
                Value* is_vec_subtype = ctx_.builder().CreateICmpEQ(subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
                Value* is_tensor_subtype = ctx_.builder().CreateICmpEQ(subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_TENSOR));
                ctx_.builder().CreateCondBr(is_vec_subtype, scheme_vec_path, heap_check_tensor);

                ctx_.builder().SetInsertPoint(heap_check_tensor);
                ctx_.builder().CreateCondBr(is_tensor_subtype, tensor_path, scalar_path);

                // Legacy VECTOR_PTR fallback (for migration period)
                ctx_.builder().SetInsertPoint(check_legacy_vec);
                ctx_.builder().CreateCondBr(is_legacy_vec, scheme_vec_path, check_tensor);

                ctx_.builder().SetInsertPoint(check_tensor);
                ctx_.builder().CreateCondBr(is_tensor, tensor_path, scalar_path);

                // Scheme vector path - use input directly
                ctx_.builder().SetInsertPoint(scheme_vec_path);
                Value* svec_ptr = tagged_.unpackPtr(point_val);
                Value* svec_len = ctx_.builder().CreateLoad(ctx_.int64Type(), svec_ptr);
                Value* svec_elems = ctx_.builder().CreateGEP(ctx_.int8Type(), svec_ptr, ConstantInt::get(ctx_.int64Type(), 8));
                Value* svec_elems_typed = ctx_.builder().CreatePointerCast(svec_elems, ctx_.ptrType());
                ctx_.builder().CreateBr(grad_rt_compute);
                BasicBlock* svec_exit = ctx_.builder().GetInsertBlock();

                // Tensor path - convert tensor elements to Scheme vector of tagged doubles
                ctx_.builder().SetInsertPoint(tensor_path);
                Value* tensor_ptr_int = tagged_.unpackInt64(point_val);
                Value* tensor_ptr = ctx_.builder().CreateIntToPtr(tensor_ptr_int, ctx_.builder().getPtrTy());
                Value* dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), tensor_ptr, 0);
                Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field);
                Value* typed_dims = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());
                Value* tensor_n = ctx_.builder().CreateLoad(ctx_.int64Type(), typed_dims);
                Value* tensor_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), tensor_ptr, 2);
                Value* tensor_elems_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), tensor_elems_field);
                Value* tensor_elems_typed = ctx_.builder().CreatePointerCast(tensor_elems_ptr, ctx_.builder().getPtrTy());

                // Allocate Scheme vector for tensor elements
                Value* tconv_size = ctx_.builder().CreateAdd(
                    ctx_.builder().CreateMul(tensor_n, ConstantInt::get(ctx_.int64Type(), tagged_size)),
                    ConstantInt::get(ctx_.int64Type(), 8));
                Value* tconv_vec = ctx_.builder().CreateCall(arena_allocate_func, {arena_ptr, tconv_size});
                ctx_.builder().CreateStore(tensor_n, tconv_vec);
                Value* tconv_elems = ctx_.builder().CreateGEP(ctx_.int8Type(), tconv_vec, ConstantInt::get(ctx_.int64Type(), 8));
                Value* tconv_elems_typed = ctx_.builder().CreatePointerCast(tconv_elems, ctx_.ptrType());

                // Copy tensor elements as tagged doubles
                Value* tconv_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "tconv_i");
                ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), tconv_i);
                BasicBlock* tconv_cond = BasicBlock::Create(ctx_.context(), "tconv_cond", current_func);
                BasicBlock* tconv_body = BasicBlock::Create(ctx_.context(), "tconv_body", current_func);
                BasicBlock* tconv_end = BasicBlock::Create(ctx_.context(), "tconv_end", current_func);
                ctx_.builder().CreateBr(tconv_cond);

                ctx_.builder().SetInsertPoint(tconv_cond);
                Value* tc_idx = ctx_.builder().CreateLoad(ctx_.int64Type(), tconv_i);
                ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(tc_idx, tensor_n), tconv_body, tconv_end);

                ctx_.builder().SetInsertPoint(tconv_body);
                Value* tc_src = ctx_.builder().CreateGEP(ctx_.int64Type(), tensor_elems_typed, tc_idx);
                Value* tc_bits = ctx_.builder().CreateLoad(ctx_.int64Type(), tc_src);
                Value* tc_dbl = ctx_.builder().CreateBitCast(tc_bits, ctx_.doubleType());
                Value* tc_tagged = tagged_.packDouble(tc_dbl);
                Value* tc_dst = ctx_.builder().CreateGEP(ctx_.taggedValueType(), tconv_elems_typed, tc_idx);
                ctx_.builder().CreateStore(tc_tagged, tc_dst);
                ctx_.builder().CreateStore(ctx_.builder().CreateAdd(tc_idx, ConstantInt::get(ctx_.int64Type(), 1)), tconv_i);
                ctx_.builder().CreateBr(tconv_cond);

                ctx_.builder().SetInsertPoint(tconv_end);
                ctx_.builder().CreateBr(grad_rt_compute);
                BasicBlock* tensor_exit = ctx_.builder().GetInsertBlock();

                // Scalar path - create 1-element Scheme vector
                ctx_.builder().SetInsertPoint(scalar_path);
                Value* scalar_val = adPointToDouble(point_val, "gradient");   // ESH-0393
                Value* scalar_vec_size = ConstantInt::get(ctx_.int64Type(), 8 + tagged_size);
                Value* scalar_vec = ctx_.builder().CreateCall(arena_allocate_func, {arena_ptr, scalar_vec_size});
                ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), scalar_vec);
                Value* scalar_elem = ctx_.builder().CreateGEP(ctx_.int8Type(), scalar_vec, ConstantInt::get(ctx_.int64Type(), 8));
                Value* scalar_elem_typed = ctx_.builder().CreatePointerCast(scalar_elem, ctx_.ptrType());
                Value* scalar_tagged = tagged_.packDouble(scalar_val);
                ctx_.builder().CreateStore(scalar_tagged, scalar_elem_typed);
                ctx_.builder().CreateBr(grad_rt_compute);
                BasicBlock* scalar_exit = ctx_.builder().GetInsertBlock();

                // Merge input paths
                ctx_.builder().SetInsertPoint(grad_rt_compute);
                PHINode* n = ctx_.builder().CreatePHI(ctx_.int64Type(), 3, "grad_n");
                n->addIncoming(svec_len, svec_exit);
                n->addIncoming(tensor_n, tensor_exit);
                n->addIncoming(ConstantInt::get(ctx_.int64Type(), 1), scalar_exit);

                PHINode* input_elems = ctx_.builder().CreatePHI(ctx_.ptrType(), 3, "grad_elems");
                input_elems->addIncoming(svec_elems_typed, svec_exit);
                input_elems->addIncoming(tconv_elems_typed, tensor_exit);
                input_elems->addIncoming(scalar_elem_typed, scalar_exit);

                // Allocate result tensor using arena with header
                Value* typed_result = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

                Value* result_dims_size = ConstantInt::get(ctx_.int64Type(), 8);
                Value* result_dims_ptr = ctx_.builder().CreateCall(arena_allocate_func, {arena_ptr, result_dims_size});
                Value* typed_result_dims = ctx_.builder().CreatePointerCast(result_dims_ptr, ctx_.builder().getPtrTy());
                ctx_.builder().CreateStore(n, typed_result_dims);
                ctx_.builder().CreateStore(typed_result_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result, 0));
                ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result, 1));
                ctx_.builder().CreateStore(n, ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result, 3));

                Value* result_elems_size = ctx_.builder().CreateMul(n, ConstantInt::get(ctx_.int64Type(), sizeof(double)));
                Value* result_elems_ptr = ctx_.builder().CreateCall(arena_allocate_func, {arena_ptr, result_elems_size});
                Value* typed_result_elems = ctx_.builder().CreatePointerCast(result_elems_ptr, ctx_.builder().getPtrTy());
                ctx_.builder().CreateStore(typed_result_elems, ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result, 2));

                // M1 CONSOLIDATION: Allocate Scheme vector for dual numbers with header
                // arena_allocate_vector_with_header creates: [header(8)] + [length(8)] + [elements]
                Value* dual_vec = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(),
                    {arena_ptr, n});
                ctx_.builder().CreateStore(n, dual_vec);
                Value* dual_elems = ctx_.builder().CreateGEP(ctx_.int8Type(), dual_vec, ConstantInt::get(ctx_.int64Type(), 8));
                Value* dual_elems_typed = ctx_.builder().CreatePointerCast(dual_elems, ctx_.ptrType());

                // ESH-0093: participate in the runtime perturbation-level
                // protocol (see the scheme-vector path below for the full
                // rationale): seed this level's slot, push the level around
                // the closure call, extract this level's coefficient.
                Value* rt_pert_level = adPertLevelLoad();
                Value* rt_lvl0 = ctx_.builder().CreateICmpEQ(rt_pert_level,
                    ConstantInt::get(ctx_.int64Type(), 0));

                // Outer loop: for each dimension i, compute partial derivative
                Value* dim_counter = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "grad_dim_i");
                ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), dim_counter);

                BasicBlock* dim_cond = BasicBlock::Create(ctx_.context(), "grad_dim_cond", current_func);
                BasicBlock* dim_body = BasicBlock::Create(ctx_.context(), "grad_dim_body", current_func);
                BasicBlock* dim_end = BasicBlock::Create(ctx_.context(), "grad_dim_end", current_func);

                ctx_.builder().CreateBr(dim_cond);

                ctx_.builder().SetInsertPoint(dim_cond);
                Value* dim_i = ctx_.builder().CreateLoad(ctx_.int64Type(), dim_counter);
                ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(dim_i, n), dim_body, dim_end);

                ctx_.builder().SetInsertPoint(dim_body);

                // Inner loop: create dual vector with tangent=1 at dim_i
                Value* inner_counter = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "grad_inner_j");
                ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), inner_counter);

                BasicBlock* inner_cond = BasicBlock::Create(ctx_.context(), "grad_inner_cond", current_func);
                BasicBlock* inner_body = BasicBlock::Create(ctx_.context(), "grad_inner_body", current_func);
                BasicBlock* inner_end = BasicBlock::Create(ctx_.context(), "grad_inner_end", current_func);

                ctx_.builder().CreateBr(inner_cond);

                ctx_.builder().SetInsertPoint(inner_cond);
                Value* inner_j = ctx_.builder().CreateLoad(ctx_.int64Type(), inner_counter);
                ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(inner_j, n), inner_body, inner_end);

                ctx_.builder().SetInsertPoint(inner_body);
                // Load primal value at position j from input elements
                Value* in_elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), input_elems, inner_j);
                Value* in_elem = ctx_.builder().CreateLoad(ctx_.taggedValueType(), in_elem_ptr);
                Value* primal_val = adPointToDouble(in_elem, "gradient");     // ESH-0393

                // Set tangent: 1.0 if j == i, else 0.0
                Value* is_active = ctx_.builder().CreateICmpEQ(inner_j, dim_i);
                Value* tangent = ctx_.builder().CreateSelect(is_active,
                    ConstantFP::get(ctx_.doubleType(), 1.0),
                    ConstantFP::get(ctx_.doubleType(), 0.0));

                // ESH-0093: seed THIS level's slot (e1 at level 0, e2 nested)
                Value* rt_zero_t = ConstantFP::get(ctx_.doubleType(), 0.0);
                Value* rt_t_e1 = ctx_.builder().CreateSelect(rt_lvl0, tangent, rt_zero_t);
                Value* rt_t_e2 = ctx_.builder().CreateSelect(rt_lvl0, rt_zero_t, tangent);
                Value* dual_num = makeDual4(ctx_, primal_val, rt_t_e1, rt_t_e2, rt_zero_t);
                Value* dual_tagged = packDualToTagged(dual_num);
                Value* dual_elem_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), dual_elems_typed, inner_j);
                ctx_.builder().CreateStore(dual_tagged, dual_elem_ptr);

                ctx_.builder().CreateStore(ctx_.builder().CreateAdd(inner_j, ConstantInt::get(ctx_.int64Type(), 1)), inner_counter);
                ctx_.builder().CreateBr(inner_cond);

                ctx_.builder().SetInsertPoint(inner_end);

                // M1 CONSOLIDATION: Pack dual vector as HEAP_PTR (header contains HEAP_SUBTYPE_VECTOR)
                Value* dual_vec_tagged = tagged_.packPtr(
                    ctx_.builder().CreatePtrToInt(dual_vec, ctx_.int64Type()),
                    ESHKOL_VALUE_HEAP_PTR);

                // Call function via closure dispatch.
                // bug-OO: a runtime function value may be a multi-arg scalar function
                // (e.g. (lambda (x y) ...)) rather than a single vectorized arg. The
                // direct-named path knows the arity at compile time and unpacks; here we
                // only have a runtime closure, so read its declared input arity (the
                // two bytes of the callable struct — see codegenClosureCall) and, for
                // arity k>1, pass the k dual elements as k separate scalar args. Arity 1
                // (or unknown/variadic) keeps the vectorized single-arg form. Without this
                // a multi-arg f was called with one vector arg, leaving its remaining
                // params uninitialised → SIGSEGV.
                Value* clo_ptr_i64 = tagged_.unpackInt64(closure_val);
                Value* clo_ptr = ctx_.builder().CreateIntToPtr(clo_ptr_i64, ctx_.ptrType());
                Value* clo_arity_declared = loadClosureArity(ctx_, clo_ptr);
                // A variadic procedure accepts one argument per point element
                // (SW-241; the VM spreads the same way), so it is called with
                // the point spread, not with the whole point as one argument.
                Value* clo_is_variadic = ctx_.builder().CreateICmpNE(
                    ctx_.builder().CreateAnd(
                        ctx_.builder().CreateLoad(ctx_.int8Type(),
                            ctx_.builder().CreateGEP(ctx_.int8Type(), clo_ptr,
                                ConstantInt::get(ctx_.int64Type(), 34))),
                        ConstantInt::get(ctx_.int8Type(), CLOSURE_FLAG_VARIADIC)),
                    ConstantInt::get(ctx_.int8Type(), 0));
                // Every coordinate, including a one-coordinate point: the
                // spread helper never hands a variadic callable the vector form.
                Value* clo_arity = ctx_.builder().CreateSelect(
                    ctx_.builder().CreateAnd(clo_is_variadic,
                        ctx_.builder().CreateICmpUGE(n, clo_arity_declared)),
                    n, clo_arity_declared, "grad_call_arity");

                /* Arity of a RUNTIME closure is only known at run time, so the
                 * point has to be spread into that many scalar arguments by a
                 * dispatch on the arity. The ceiling was 8, and arity 9+ fell
                 * into the vectorized default: an arity-12 loss reached through
                 * a wrapper (e.g. (define (gwrap f p) (gradient f p))) was
                 * called with ONE vector argument, so it produced nothing at all
                 * while the same loss called directly by name was correct. The
                 * ceiling is now GRAD_MAX_ARITY (32) and anything above it
                 * raises a named error instead of silently taking the vector
                 * path.
                 *
                 * The dispatch itself is emitted ONCE PER MODULE, out of line —
                 * getOrCreateGradSpreadHelper() in llvm_codegen.cpp, which also
                 * documents why: inlining one fully expanded closure call per
                 * arity here cost ~1.03M lines of stdlib IR across the six
                 * gradient sites (2.7x the whole stdlib) and, because Windows
                 * cannot discard weak_any stdlib definitions, +92s of opt/llc on
                 * every user compile. The helper owns the ceiling, the raise and
                 * the arity-0/1/variadic vector form. */
                if (!gradient_spread_call_callback_) {
                    eshkol_error("gradient: runtime-closure arity spread helper not configured");
                    return nullptr;
                }
                // ESH-0093: the callee body runs one forward level deeper
                adPertLevelStore(ctx_.builder().CreateAdd(rt_pert_level,
                    ConstantInt::get(ctx_.int64Type(), 1)));
                Value* call_result = gradient_spread_call_callback_(closure_val, dual_vec_tagged,
                    dual_elems_typed, clo_arity, callback_context_);
                if (!call_result) {
                    eshkol_error("gradient: failed to call runtime closure");
                    return nullptr;
                }

                // ESH-0093: pop the perturbation level
                adPertLevelStore(rt_pert_level);

                // CONSTANT RESULT FIX: Check if result is a dual number before unpacking
                // If function returns a constant (not using its argument), it won't be dual
                Value* rt_result_type = tagged_.getType(call_result);
                Value* rt_result_base = tagged_.getBaseType(rt_result_type);
                Value* rt_is_dual = ctx_.builder().CreateICmpEQ(rt_result_base,
                    ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER));

                BasicBlock* rt_dual_bb = BasicBlock::Create(ctx_.context(), "grad_rt_dual", current_func);
                BasicBlock* rt_const_bb = BasicBlock::Create(ctx_.context(), "grad_rt_const", current_func);
                BasicBlock* rt_merge_bb = BasicBlock::Create(ctx_.context(), "grad_rt_merge", current_func);

                ctx_.builder().CreateCondBr(rt_is_dual, rt_dual_bb, rt_const_bb);

                // Dual path: extract THIS level's coefficient (e1 at level 0,
                // e2 nested). ESH-0093: composes with an inner derivative's
                // e2-slice return — see the scheme-vector path for details.
                ctx_.builder().SetInsertPoint(rt_dual_bb);
                Value* rt_result_dual = unpackDualFromTagged(call_result);
                Value* rt_dual_deriv = ctx_.builder().CreateSelect(rt_lvl0,
                    dualField(ctx_, rt_result_dual, 1), dualField(ctx_, rt_result_dual, 2));
                ctx_.builder().CreateBr(rt_merge_bb);
                BasicBlock* rt_dual_exit = ctx_.builder().GetInsertBlock();

                // Constant path: derivative is 0.0
                ctx_.builder().SetInsertPoint(rt_const_bb);
                Value* rt_zero_deriv = ConstantFP::get(ctx_.doubleType(), 0.0);
                ctx_.builder().CreateBr(rt_merge_bb);
                BasicBlock* rt_const_exit = ctx_.builder().GetInsertBlock();

                // Merge paths
                ctx_.builder().SetInsertPoint(rt_merge_bb);
                PHINode* deriv = ctx_.builder().CreatePHI(ctx_.doubleType(), 2, "grad_deriv");
                deriv->addIncoming(rt_dual_deriv, rt_dual_exit);
                deriv->addIncoming(rt_zero_deriv, rt_const_exit);

                // Store derivative in result tensor
                Value* result_elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_result_elems, dim_i);
                Value* deriv_bits = ctx_.builder().CreateBitCast(deriv, ctx_.int64Type());
                ctx_.builder().CreateStore(deriv_bits, result_elem_ptr);

                ctx_.builder().CreateStore(ctx_.builder().CreateAdd(dim_i, ConstantInt::get(ctx_.int64Type(), 1)), dim_counter);
                ctx_.builder().CreateBr(dim_cond);

                ctx_.builder().SetInsertPoint(dim_end);
                Value* result_int = ctx_.builder().CreatePtrToInt(typed_result, ctx_.int64Type());
                Value* result_tagged = tagged_.packPtr(result_int, ESHKOL_VALUE_HEAP_PTR);
                ctx_.builder().CreateStore(result_tagged, rt_result_slot);
                ctx_.builder().CreateBr(grad_rt_done);

                ctx_.builder().SetInsertPoint(grad_rt_done);
                return gradientInPointShape(
                    ctx_.builder().CreateLoad(ctx_.taggedValueType(), rt_result_slot),
                    point_val);
}

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
