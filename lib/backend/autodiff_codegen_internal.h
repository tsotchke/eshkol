#ifndef ESHKOL_BACKEND_AUTODIFF_CODEGEN_INTERNAL_H
#define ESHKOL_BACKEND_AUTODIFF_CODEGEN_INTERNAL_H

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

#if LLVM_VERSION_MAJOR >= 21
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getOrInsertDeclaration(mod, id, types)
#else
#define ESHKOL_GET_INTRINSIC(mod, id, types) llvm::Intrinsic::getDeclaration(mod, id, types)
#endif

namespace eshkol {

bool adDeclaredUserArity(const llvm::Function* func_ptr, uint64_t& arity);
uint64_t adResolveValueArity(llvm::Function* func_ptr, uint64_t table_arity);
bool adIsTensorValuedBuiltin(const char* cname);
bool adAstUsesTensorOps(
        const eshkol_ast_t* ast,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies = nullptr,
        std::unordered_set<std::string>* visited = nullptr,
        int depth = 0,
        bool kernels_only = false);
bool adAstRoutesThroughCons(
        const eshkol_ast_t* ast,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies = nullptr,
        std::unordered_set<std::string>* visited = nullptr,
        int depth = 0);
bool adArity1WholePointTensorBody(
        const eshkol_ast_t* fn,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies,
        const std::string& body_key,
        const char* fallback_param);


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
inline bool isTcoLoopAlloca(llvm::Value* v) {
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


/** @brief Get or declare `eshkol_taylor_seed_tagged` (arena*, point tagged*, order i32, out tagged*) -> void, the runtime Taylor-tower seeding kernel. */
inline llvm::Function* getTaylorSeedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_seed_tagged")) return f;
    // void eshkol_taylor_seed_tagged(arena*, const tagged* point, i32 order, tagged* out)
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p, p, ctx.int32Type(), p}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_seed_tagged", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_extract` (tower tagged*, n i32) -> double, extracting a bare k-th derivative as a double from a Taylor tower. */
inline llvm::Function* getTaylorExtractFunc(CodegenContext& ctx) {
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
inline llvm::Function* getTaylorExtractTaggedFunc(CodegenContext& ctx) {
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
inline llvm::Function* getTaylorHasTangentFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_has_tangent")) return f;
    // i32 eshkol_taylor_has_tangent(const tagged* tower)
    auto* ft = llvm::FunctionType::get(ctx.int32Type(), {ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_has_tangent", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_extract_tangent` (tower tagged*, n i32) -> double, extracting the seed-tangent of the k-th coefficient (ESH-0190/P5 reverse-over-Taylor). */
inline llvm::Function* getTaylorExtractTangentFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract_tangent")) return f;
    // double eshkol_taylor_extract_tangent(const tagged* tower, i32 n)
    auto* ft = llvm::FunctionType::get(ctx.doubleType(),
        {ctx.ptrType(), ctx.int32Type()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_extract_tangent", &ctx.module());
}

/** @brief Exact/tagged counterpart of eshkol_taylor_extract_tangent(). */
inline llvm::Function* getTaylorExtractTangentTaggedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_extract_tangent_tagged")) return f;
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {ctx.ptrType(), ctx.ptrType(), ctx.int32Type(), ctx.ptrType()}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                   "eshkol_taylor_extract_tangent_tagged", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_lift_ad_node` (arena*, node void*, order i32, out tagged*) -> void, lifting a reverse-tape AD node into a dual-tower constant. */
inline llvm::Function* getTaylorLiftAdNodeFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_taylor_lift_ad_node")) return f;
    // void eshkol_taylor_lift_ad_node(arena*, void* node, i32 order, tagged* out)
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p, p, ctx.int32Type(), p}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_taylor_lift_ad_node", &ctx.module());
}
/** @brief Get or declare `eshkol_taylor_coeffs_list` (arena*, tower tagged*, k i32, tape*, out tagged*) -> void, extracting the first K+1 Taylor coefficients as a Scheme list without discarding an attached perturbation. */
inline llvm::Function* getTaylorCoeffsFunc(CodegenContext& ctx) {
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
inline llvm::Value* emitRetryArm(CodegenContext& ctx, llvm::Value* tape_or_null) {
    llvm::FunctionCallee f = ctx.module().getOrInsertFunction("eshkol_ad_retry_arm",
        llvm::FunctionType::get(ctx.ptrType(), {ctx.ptrType()}, false));
    return ctx.builder().CreateCall(f, {tape_or_null});
}
/** @brief Get or declare `eshkol_ad_nested_seed` (arena*, point tagged*, order i32, level i64, tower_pass i32, tower_depth i64, out tagged*) -> i64 route (ADR-0027, ADR-0057). */
inline llvm::Function* getAdNestedSeedFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_ad_nested_seed")) return f;
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.int64Type(),
        {p /*arena*/, p /*point*/, ctx.int32Type() /*order*/, ctx.int64Type() /*level*/,
         ctx.int32Type() /*tower_pass*/, ctx.int64Type() /*tower_depth*/, p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_ad_nested_seed", &ctx.module());
}
/** @brief Get or declare `eshkol_ad_nested_extract` (arena*, result tagged*, route i64, order i32, want_list i32, out tagged*) -> void (ADR-0027, ADR-0057). */
inline llvm::Function* getAdNestedExtractFunc(CodegenContext& ctx) {
    if (auto* f = ctx.module().getFunction("eshkol_ad_nested_extract")) return f;
    llvm::Type* p = ctx.ptrType();
    auto* ft = llvm::FunctionType::get(ctx.voidType(),
        {p /*arena*/, p /*result*/, ctx.int64Type() /*route*/, ctx.int32Type() /*order*/,
         ctx.int32Type() /*want_list*/, p /*out*/}, false);
    return llvm::Function::Create(ft, llvm::Function::ExternalLinkage,
                                  "eshkol_ad_nested_extract", &ctx.module());
}

bool adFunctionUsesTensors(llvm::Function* func_ptr);
bool denseTensorADNodesEnabled();
llvm::Value* loadClosureArity(eshkol::CodegenContext& ctx, llvm::Value* closure_ptr);

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
#endif // ESHKOL_BACKEND_AUTODIFF_CODEGEN_INTERNAL_H
