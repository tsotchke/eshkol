// Extracted modular AutodiffCodegen translation unit (zero behavior change).
#include "autodiff_codegen_internal.h"

#ifdef ESHKOL_LLVM_BACKEND_ENABLED

namespace eshkol {

namespace {

// Op-code enums generated from the shared X-macro table.
enum {
#define TAYLOR_BIN(name, opcode, sexpr) TMONO_OP_##name = (opcode),
#include "../core/taylor_recurrences.def"
};
enum {
#define TAYLOR_UN(name, opcode, sexpr, testfn, x0) TMONO_UOP_##name = (opcode),
#include "../core/taylor_recurrences.def"
};

// spelling -> opcode whitelists (single source of truth: the .def).
static const std::unordered_map<std::string,int>& monoBinOps() {
    static const std::unordered_map<std::string,int> m = {
#define TAYLOR_BIN(name, opcode, sexpr) { sexpr, (opcode) },
#include "../core/taylor_recurrences.def"
    };
    return m;
}
static const std::unordered_map<std::string,int>& monoUnOps() {
    static const std::unordered_map<std::string,int> m = {
#define TAYLOR_UN(name, opcode, sexpr, testfn, x0) { sexpr, (opcode) },
#include "../core/taylor_recurrences.def"
    };
    return m;
}

// ── ESH-0394 / SW-159..162: eligibility for the EXACT tier ──────────────────
//
// EARLIER DESIGN (removed): this used to run a static AST whitelist
// (`towerSafeExpr`/`towerSafeCallee`, reusing TaylorMonoEmitter::matchExpr's
// primitive set) over both the differentiand's body and the point expression,
// and declined the exact tier -- unconditionally, falling back to the
// always-inexact jet path -- the moment either one stepped outside it. That
// silently demoted results that WERE exact at run time whenever the source
// merely LOOKED unprovable to the whitelist: a composed call a few frames
// deep (SW-159), a reference to a top-level `define`d constant instead of an
// inline literal (SW-160), or a point expression built from anything but a
// bare literal/variable/def-table primitive -- `(car ts)` inside a loop,
// notably (SW-161). None of those change whether the computation is exact;
// they only change whether a SYNTACTIC pattern-match can prove it in advance.
//
// CURRENT DESIGN: exactness is a RUNTIME property of the carrier, not a
// static property of the source text. `adExactTowerGate()` below reads the
// point's tag at run time to choose the route, and the tower's own arithmetic
// (`+ - * /` and non-negative-integer `expt` dispatch on the operand's tag,
// carrier-first since PR #630) keeps a value exact through composition by
// ordinary R7RS contagion, demoting to f64 only where the value ITSELF turns
// inexact (a transcendental, or an inexact operand). This is exactly the
// mechanism `derivative-n`/`taylor` already rely on unconditionally, with no
// whitelist at all (see taylorApiCore()'s callers) -- routing `derivative`/
// `gradient`/`hessian` through the very same pass at an exact point extends
// them no risk beyond what `derivative-n`/`taylor` already carry today, since
// `(derivative f x) == (derivative-n f x 1)` is exactly the contract this
// tier exists to uphold.
//
// What remains a STATIC check (adExactTowerEligible(), below) is therefore
// purely structural, never a purity/whitelist proof: can `function_ast` be
// resolved to the single-parameter shape taylorApiCore()'s synthetic
// derivative_op requires? And a point expression no longer needs to be
// provably pure to be evaluated safely: tryExactTowerRoute() evaluates it
// exactly ONCE and threads that value into the exact arm via
// `exactTierPrecomputedPoint_` instead of asking codegen a second time, so
// side effects (or their absence) are simply not this tier's concern.

class TaylorMonoEmitter {
public:
    using V = std::vector<llvm::Value*>;
    TaylorMonoEmitter(eshkol::CodegenContext& ctx, int K, std::string param, llvm::Value* x0)
        : ctx_(ctx), K_(K), n_(K + 1), param_(std::move(param)), x0_(x0) {}

    // Returns the matched series (n_ SSA doubles) or an empty vector to signal
    // "does not match the whitelist -> caller must fall back to the runtime path".
    V emit(const eshkol_ast* body) { return matchExpr(body); }

private:
    eshkol::CodegenContext& ctx_;
    int K_, n_;
    std::string param_;
    llvm::Value* x0_;

    llvm::IRBuilder<>& b() { return ctx_.builder(); }
    llvm::Type* dty() { return ctx_.doubleType(); }
    /** @brief Build an f64 SSA constant `v` (an unrolled tower coefficient literal). */
    llvm::Value* cst(double v) { return llvm::ConstantFP::get(dty(), v); }
    V zeros() { return V(n_, cst(0.0)); }

    /** @brief Emit `llvm.fma.f64(a, bb, c)` — used for the ascending-j Cauchy-product
     *  reductions in the recurrence emitters so the unrolled IR matches
     *  runtime_taylor.c's kernels bit-for-bit. */
    llvm::Value* fma3(llvm::Value* a, llvm::Value* bb, llvm::Value* c) {
        // SW-222: zfma of runtime_taylor.c -- `a` is the perturbation
        // factor, and an exactly zero one contributes nothing, even against
        // an infinite `bb`.
        llvm::Function* f = ESHKOL_GET_INTRINSIC(&ctx_.module(), llvm::Intrinsic::fma, {dty()});
        return b().CreateSelect(b().CreateFCmpOEQ(a, cst(0.0)), c, b().CreateCall(f, {a, bb, c}));
    }
    /** @brief zfma_ij of runtime_taylor.c: a Cauchy-product term u_i w_j, where
     *  a coefficient of index 0 is a primal and keeps IEEE semantics. */
    llvm::Value* fmaIJ(llvm::Value* a, int i, llvm::Value* bb, int j, llvm::Value* c) {
        llvm::Function* f = ESHKOL_GET_INTRINSIC(&ctx_.module(), llvm::Intrinsic::fma, {dty()});
        llvm::Value* absent = nullptr;
        if (i > 0) absent = b().CreateFCmpOEQ(a, cst(0.0));
        if (j > 0) {
            llvm::Value* bz = b().CreateFCmpOEQ(bb, cst(0.0));
            absent = absent ? b().CreateOr(absent, bz) : bz;
        }
        llvm::Value* r = b().CreateCall(f, {a, bb, c});
        return absent ? b().CreateSelect(absent, c, r) : r;
    }
    /** @brief Call (declaring if needed) a unary double libm function `name(x)`,
     *  e.g. "exp"/"log"/"sin"/"cos"/"fabs". */
    llvm::Value* libm1(const char* name, llvm::Value* x) {
        llvm::Function* f = ctx_.module().getFunction(name);
        if (!f) {
            auto* ft = llvm::FunctionType::get(dty(), {dty()}, false);
            f = llvm::Function::Create(ft, llvm::Function::ExternalLinkage, name, &ctx_.module());
        }
        return b().CreateCall(f, {x});
    }
    /** @brief Call (declaring if needed) a binary double libm function `name(x, y)`,
     *  e.g. "pow". */
    llvm::Value* libm2(const char* name, llvm::Value* x, llvm::Value* y) {
        llvm::Function* f = ctx_.module().getFunction(name);
        if (!f) {
            auto* ft = llvm::FunctionType::get(dty(), {dty(), dty()}, false);
            f = llvm::Function::Create(ft, llvm::Function::ExternalLinkage, name, &ctx_.module());
        }
        return b().CreateCall(f, {x, y});
    }

    // ---- recurrence emitters: mirror runtime_taylor.c tr_* operation-for-operation ----
    V e_add(const V& u, const V& w) { V s(n_); for (int k = 0; k < n_; k++) s[k] = b().CreateFAdd(u[k], w[k]); return s; }
    V e_sub(const V& u, const V& w) { V s(n_); for (int k = 0; k < n_; k++) s[k] = b().CreateFSub(u[k], w[k]); return s; }
    V e_neg(const V& u)             { V s(n_); for (int k = 0; k < n_; k++) s[k] = b().CreateFNeg(u[k]); return s; }

    V e_mul(const V& u, const V& w) {
        V s(n_);
        for (int k = 0; k < n_; k++) {
            if (k == 0) { s[0] = b().CreateFMul(u[0], w[0]); continue; }   // the primal: IEEE
            llvm::Value* acc = cst(0.0);
            for (int j = 0; j <= k; j++) acc = fmaIJ(u[j], j, w[k - j], k - j, acc);
            s[k] = acc;
        }
        return s;
    }
    V e_div(const V& u, const V& w) {
        V s(n_);
        for (int k = 0; k < n_; k++) {
            llvm::Value* acc = u[k];
            for (int j = 1; j <= k; j++) acc = fma3(b().CreateFNeg(w[j]), s[k - j], acc);
            s[k] = b().CreateFDiv(acc, w[0]);
        }
        return s;
    }
    V e_exp(const V& u) {
        V s(n_);
        s[0] = libm1("exp", u[0]);
        for (int k = 1; k < n_; k++) {
            llvm::Value* acc = cst(0.0);
            for (int j = 1; j <= k; j++) {
                llvm::Value* ju = b().CreateFMul(cst((double)j), u[j]);
                acc = fma3(ju, s[k - j], acc);
            }
            s[k] = b().CreateFDiv(acc, cst((double)k));
        }
        return s;
    }
    V e_log(const V& u) {
        V s(n_);
        s[0] = libm1("log", u[0]);
        for (int k = 1; k < n_; k++) {
            llvm::Value* acc = cst(0.0);
            for (int j = 1; j <= k - 1; j++) {
                llvm::Value* ju = b().CreateFMul(cst((double)j), s[j]);
                acc = fma3(ju, u[k - j], acc);
            }
            llvm::Value* t = b().CreateFDiv(acc, cst((double)k));
            llvm::Value* num = b().CreateFSub(u[k], t);
            s[k] = b().CreateFDiv(num, u[0]);
        }
        return s;
    }
    /**
     * @brief Jointly compute the Taylor-coefficient series for sin(u) and cos(u).
     *
     * Coupled recurrence (sin and cos derivatives feed each other), computed
     * together in one pass mirroring runtime_taylor.c's tr_sin_cos kernel;
     * matchExpr()'s `sin`/`cos`/`tan` cases each call this and pick the needed
     * output(s) (tan = so/co).
     *
     * @param u Input series (Taylor coefficients of the argument).
     * @param so Output: sin(u) series, sized/filled in place.
     * @param co Output: cos(u) series, sized/filled in place.
     */
    void e_sincos(const V& u, V& so, V& co) {
        so.assign(n_, nullptr); co.assign(n_, nullptr);
        so[0] = libm1("sin", u[0]);
        co[0] = libm1("cos", u[0]);
        for (int k = 1; k < n_; k++) {
            llvm::Value* as = cst(0.0);
            llvm::Value* ac = cst(0.0);
            for (int j = 1; j <= k; j++) {
                llvm::Value* ju = b().CreateFMul(cst((double)j), u[j]);
                as = fma3(ju, co[k - j], as);
                ac = fma3(ju, so[k - j], ac);
            }
            so[k] = b().CreateFDiv(as, cst((double)k));
            co[k] = b().CreateFDiv(b().CreateFNeg(ac), cst((double)k));
        }
    }
    // SW-225: tr_pow_at_zero of runtime_taylor.c, operation for operation, as
    // straight-line SSA selected when u_0 == 0 (the recurrence is 0/0 there).
    V e_pow_at_zero(const V& u, double r) {
        if (r == std::floor(r) && std::fabs(r) <= 1073741824.0) {
            int64_t p = (int64_t)r;
            uint64_t e = p < 0 ? (uint64_t)(-p) : (uint64_t)p;
            V acc = zeros();
            acc[0] = cst(1.0);
            V base = u;
            while (e) {
                if (e & 1u) acc = e_mul(acc, base);
                e >>= 1;
                if (e) base = e_mul(base, base);
            }
            if (p >= 0) return acc;
            V one = zeros();
            one[0] = cst(1.0);
            return e_div(one, acc);
        }
        V s(n_);
        s[0] = libm2("pow", u[0], cst(r));
        for (int k = 1; k < n_; k++) s[k] = cst(0.0);   // u is 0 to this order
        double nan = std::numeric_limits<double>::quiet_NaN();
        double inf = std::numeric_limits<double>::infinity();
        for (int m = n_ - 1; m >= 1; m--) {            // the first nonzero u_m wins
            llvm::Value* nonzero = b().CreateFCmpUNE(u[m], cst(0.0));
            llvm::Value* u1_neg = b().CreateFCmpOLT(u[1], cst(0.0));
            llvm::Value* u1_nan = b().CreateFCmpUNO(u[1], u[1]);
            double falling = 1.0;
            for (int k = 1; k < n_; k++) {
                falling *= (r - (double)(k - 1)) < 0.0 ? -1.0 : 1.0;
                llvm::Value* v;
                if ((double)k < (double)m * r) v = cst(0.0);
                else if (m > 1) v = cst(nan);
                else {
                    llvm::Value* signed_inf = (k & 1)
                        ? b().CreateSelect(u1_neg, cst(-falling * inf), cst(falling * inf))
                        : cst(falling * inf);
                    v = b().CreateSelect(u1_nan, cst(nan), signed_inf);
                }
                s[k] = b().CreateSelect(nonzero, v, s[k]);
            }
        }
        return s;
    }
    V e_pow_const(const V& u, double r) {
        V rec = e_pow_recurrence(u, r);
        if (n_ < 2) return rec;
        V z = e_pow_at_zero(u, r);
        llvm::Value* at_zero = b().CreateFCmpOEQ(u[0], cst(0.0));
        for (int k = 0; k < n_; k++) rec[k] = b().CreateSelect(at_zero, z[k], rec[k]);
        return rec;
    }
    V e_pow_recurrence(const V& u, double r) {
        V s(n_);
        s[0] = libm2("pow", u[0], cst(r));
        for (int k = 1; k < n_; k++) {
            llvm::Value* acc = cst(0.0);
            for (int j = 1; j <= k; j++) {
                double coeff = ((double)j * r - (double)(k - j));
                llvm::Value* term = b().CreateFMul(cst(coeff), u[j]);
                acc = fma3(term, s[k - j], acc);
            }
            llvm::Value* denom = b().CreateFMul(cst((double)k), u[0]);
            s[k] = b().CreateFDiv(acc, denom);
        }
        return s;
    }
    V e_abs(const V& u) {
        V s(n_);
        s[0] = libm1("fabs", u[0]);
        llvm::Value* isneg = b().CreateFCmpOLT(u[0], cst(0.0));
        llvm::Value* ispos = b().CreateFCmpOGT(u[0], cst(0.0));
        llvm::Value* sgn = b().CreateSelect(isneg, cst(-1.0),
            b().CreateSelect(ispos, cst(1.0), cst(0.0)));
        for (int k = 1; k < n_; k++) s[k] = b().CreateFMul(sgn, u[k]);
        return s;
    }
    V e_relu(const V& u) {
        V s(n_);
        llvm::Value* active = b().CreateFCmpOGT(u[0], cst(0.0));
        for (int k = 0; k < n_; k++) s[k] = b().CreateSelect(active, u[k], cst(0.0));
        return s;
    }
    V e_sigmoid(const V& u) {
        V one = zeros();
        one[0] = cst(1.0);
        V positive = e_div(one, e_add(one, e_exp(e_neg(u))));
        V eu = e_exp(u);
        V negative = e_div(eu, e_add(one, eu));
        V s(n_);
        llvm::Value* nonnegative = b().CreateFCmpOGE(u[0], cst(0.0));
        for (int k = 0; k < n_; k++)
            s[k] = b().CreateSelect(nonnegative, positive[k], negative[k]);
        return s;
    }
    V e_sinh(const V& u) {
        V ep = e_exp(u), em = e_exp(e_neg(u)), s(n_);
        for (int k = 0; k < n_; k++) s[k] = b().CreateFMul(cst(0.5), b().CreateFSub(ep[k], em[k]));
        return s;
    }
    V e_cosh(const V& u) {
        V ep = e_exp(u), em = e_exp(e_neg(u)), s(n_);
        for (int k = 0; k < n_; k++) s[k] = b().CreateFMul(cst(0.5), b().CreateFAdd(ep[k], em[k]));
        return s;
    }
    V e_tanh(const V& u) {
        V two = zeros();
        two[0] = cst(2.0);
        V scaled = e_mul(two, u);
        V sig = e_sigmoid(scaled);
        V one = zeros();
        one[0] = cst(1.0);
        V result(n_);
        for (int k = 0; k < n_; k++) {
            V term = (k == 0) ? one : zeros();
            result[k] = b().CreateFSub(b().CreateFMul(cst(2.0), sig[k]), term[k]);
        }
        return result;
    }

    /** @brief Match a compile-time-literal (int or double) scalar exponent for
     *  pow/expt; returns false (leaving *out untouched) for anything else so the
     *  caller bails to the runtime fallback. */
    bool constScalar(const eshkol_ast* e, double* out) {
        if (!e) return false;
        if (e->type == ESHKOL_INT64)  { *out = (double)e->int64_val; return true; }
        if (e->type == ESHKOL_DOUBLE) { *out = e->double_val; return true; }
        return false;
    }

    V matchExpr(const eshkol_ast* e) {
        if (!e) return {};
        if (e->type == ESHKOL_INT64)  { V s = zeros(); s[0] = cst((double)e->int64_val); return s; }
        if (e->type == ESHKOL_DOUBLE) { V s = zeros(); s[0] = cst(e->double_val); return s; }
        if (e->type == ESHKOL_VAR) {
            if (e->variable.id && param_ == e->variable.id) {
                V s = zeros(); s[0] = x0_; if (K_ >= 1) s[1] = cst(1.0); return s;
            }
            return {};  // foreign variable (capture / global) -> bail
        }
        if (e->type != ESHKOL_OP || e->operation.op != ESHKOL_CALL_OP) return {};
        const auto& call = e->operation.call_op;
        const eshkol_ast* f = call.func;
        if (!f || f->type != ESHKOL_VAR || !f->variable.id) return {};
        std::string head = f->variable.id;
        uint64_t nargs = call.num_vars;
        const eshkol_ast* args = call.variables;
        if (nargs > 0 && !args) return {};
        auto arg = [&](uint64_t i) -> V { return matchExpr(&args[i]); };

        // --- binary / n-ary arithmetic, dispatched by the .def op-code ---
        auto bit = monoBinOps().find(head);
        if (bit != monoBinOps().end()) {
            switch (bit->second) {
                case TMONO_OP_add: {
                    if (nargs == 0) return zeros();
                    V acc = arg(0); if (acc.empty()) return {};
                    for (uint64_t i = 1; i < nargs; i++) { V w = arg(i); if (w.empty()) return {}; acc = e_add(acc, w); }
                    return acc;
                }
                case TMONO_OP_mul: {
                    if (nargs == 0) { V s = zeros(); s[0] = cst(1.0); return s; }
                    V acc = arg(0); if (acc.empty()) return {};
                    for (uint64_t i = 1; i < nargs; i++) { V w = arg(i); if (w.empty()) return {}; acc = e_mul(acc, w); }
                    return acc;
                }
                case TMONO_OP_sub: {
                    if (nargs == 0) return {};
                    V a0 = arg(0); if (a0.empty()) return {};
                    if (nargs == 1) return e_neg(a0);            // unary minus
                    V acc = a0;
                    for (uint64_t i = 1; i < nargs; i++) { V w = arg(i); if (w.empty()) return {}; acc = e_sub(acc, w); }
                    return acc;
                }
                case TMONO_OP_div: {
                    if (nargs == 0) return {};
                    V a0 = arg(0); if (a0.empty()) return {};
                    if (nargs == 1) { V one = zeros(); one[0] = cst(1.0); return e_div(one, a0); }  // reciprocal
                    V acc = a0;
                    for (uint64_t i = 1; i < nargs; i++) { V w = arg(i); if (w.empty()) return {}; acc = e_div(acc, w); }
                    return acc;
                }
                case TMONO_OP_pow: {
                    if (nargs != 2) return {};
                    V base = arg(0); if (base.empty()) return {};
                    double r; if (!constScalar(&args[1], &r)) return {};   // non-const exponent -> bail
                    return e_pow_const(base, r);
                }
                default: return {};
            }
        }
        if (head == "expt" && nargs == 2) {
            V base = arg(0); if (base.empty()) return {};
            double r; if (!constScalar(&args[1], &r)) return {};
            return e_pow_const(base, r);
        }

        // --- unary math, dispatched by the .def op-code ---
        auto uit = monoUnOps().find(head);
        if ((uit != monoUnOps().end() && nargs == 1)) {
            V u = arg(0); if (u.empty()) return {};
            switch (uit->second) {
                case TMONO_UOP_neg:  return e_neg(u);
                case TMONO_UOP_exp:  return e_exp(u);
                case TMONO_UOP_log:  return e_log(u);
                case TMONO_UOP_sin:  { V so, co; e_sincos(u, so, co); return so; }
                case TMONO_UOP_cos:  { V so, co; e_sincos(u, so, co); return co; }
                case TMONO_UOP_tan:  { V so, co; e_sincos(u, so, co); return e_div(so, co); }
                case TMONO_UOP_sqrt: return e_pow_const(u, 0.5);
                case TMONO_UOP_abs:  return e_abs(u);
                case TMONO_UOP_sinh: return e_sinh(u);
                case TMONO_UOP_cosh: return e_cosh(u);
                case TMONO_UOP_tanh: return e_tanh(u);
                case TMONO_UOP_relu: return e_relu(u);
                case TMONO_UOP_sigmoid: return e_sigmoid(u);
                default: return {};
            }
        }
        if (head == "fabs" && nargs == 1) { V u = arg(0); if (u.empty()) return {}; return e_abs(u); }

        return {};  // anything else -> bail (safe fallback to runtime path)
    }
};

}  // anonymous namespace

/**
 * @brief Attempt no-heap, compile-time-K monomorphization of a Taylor tower
 *        (ESH-0187): emit the whole order-K expansion as unrolled, branch-free
 *        straight-line SSA instead of the generic heap-tower runtime path.
 *
 * Only applies when `function_ast` is a single-parameter inline lambda (or a
 * VAR naming a single-arg top-level define) whose body is a pure arithmetic
 * expression tree built entirely from the primitives whitelisted in
 * taylor_recurrences.def (the single source of truth shared with the runtime
 * kernel in runtime_taylor.c). `point_ast` must reduce, via
 * `eshkol_taylor_c0`, to a compile-time-provably-inexact (raw double) x0 —
 * anything that might be exact at runtime (boxed int64/rational/bignum) bails
 * to preserve R7RS exactness contagion (design section 9). TaylorMonoEmitter
 * walks the body (matchExpr()), transliterating each recognized operation
 * (add/sub/mul/div/pow/exp/log/sin/cos/tan/sqrt/abs/sinh/cosh/tanh) into the
 * matching Cauchy-product / FMA recurrence, operation-for-operation identical
 * to the runtime tr_* kernels, so mono(K) == runtime(K) bit-for-bit. Returns
 * nullptr (falling back to the unchanged runtime/heap path via
 * taylorApiCore()) if K is out of range, the body doesn't match the
 * whitelist, or the point isn't a plain double.
 *
 * For `TowerMode::DERIV_N`, the result is `K! * c[K]` (the K-th derivative at
 * x0). For `TowerMode::COEFFS`, the K+1 SSA coefficients are packed into a
 * freshly-consed Scheme list `c[0]..c[K]` — the only heap allocation is that
 * returned list, since the tower's working storage stays entirely in SSA.
 *
 * @param function_ast The single-parameter lambda or named-define AST being
 *        differentiated/expanded.
 * @param point_ast The evaluation point AST (must reduce to a literal double).
 * @param K The (already compile-time-known) Taylor order.
 * @param mode Whether to return the K-th derivative value or the full
 *        coefficient list.
 * @return The packed derivative double, the packed coefficient list, or
 *         nullptr if monomorphization does not apply (caller should fall back
 *         to taylorApiCore()).
 */
llvm::Value* AutodiffCodegen::tryMonomorphizedTaylor(const eshkol_ast* function_ast,
                                                     const eshkol_ast* point_ast,
                                                     int K, TowerMode mode) {
    using namespace llvm;
    if (!function_ast || !point_ast) return nullptr;
    if (K < 0 || K > 64) return nullptr;          // sane cap; above -> runtime path
    if (!codegen_ast_callback_) return nullptr;
    if (mode != TowerMode::DERIV_N && mode != TowerMode::COEFFS) return nullptr;

    // Resolve the target to (param name, body): either an inline single-param
    // lambda, or a VAR naming a single-arg top-level define.
    std::string param;
    const eshkol_ast* body = nullptr;
    if (function_ast->type == ESHKOL_OP && function_ast->operation.op == ESHKOL_LAMBDA_OP) {
        const auto& L = function_ast->operation.lambda_op;
        if (L.num_params != 1 || !L.parameters || !L.body) return nullptr;
        if (!L.parameters[0].variable.id) return nullptr;
        param = L.parameters[0].variable.id;
        body = L.body;
    } else if (function_ast->type == ESHKOL_VAR) {
        if (!function_def_ast_ || !function_ast->variable.id) return nullptr;
        auto it = function_def_ast_->find(function_ast->variable.id);
        if (it == function_def_ast_->end() || !it->second) return nullptr;
        const eshkol_ast* def = it->second;
        if (def->type != ESHKOL_OP || def->operation.op != ESHKOL_DEFINE_OP) return nullptr;
        const auto& D = def->operation.define_op;
        if (!D.is_function || D.num_params != 1 || !D.parameters || !D.value) return nullptr;
        if (!D.parameters[0].variable.id) return nullptr;
        param = D.parameters[0].variable.id;
        body = D.value;
    } else {
        return nullptr;
    }

    // Evaluate the point and reduce it to x0 exactly as the runtime seed does
    // (eshkol_taylor_seed_tagged -> tagged_scalar_value == eshkol_taylor_c0),
    // so x0 is bit-identical to the runtime path for any point representation.
    //
    // ESH-0191 (P6): the monomorphized tier stores the tower as stack DOUBLES
    // only -- it cannot represent an exact int64/bignum/rational coefficient.
    // A raw integer point is EXACT by R7RS convention, and a boxed tagged
    // value MAY be exact at runtime (int64/rational/bignum); silently
    // SIToFP-ing (former behavior) or unconditionally accepting either would
    // defeat exactness contagion (design section 9). Bail to the unchanged
    // P1 runtime/heap path (taylorApiCore), which decides F64 vs RATIONAL
    // correctly from the point's actual exactness -- only a point PROVABLY
    // inexact at compile time (a raw double) is eligible for monomorphization.
    Value* point_raw = codegen_ast_callback_(const_cast<eshkol_ast*>(point_ast), callback_context_);
    if (!point_raw) return nullptr;
    Value* point_tagged;
    if (point_raw->getType()->isDoubleTy())
        point_tagged = tagged_.packDouble(point_raw);
    else
        return nullptr;

    Value* x0;
    {
        Function* fn = ctx_.builder().GetInsertBlock()->getParent();
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        Value* pslot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "mono_point");
        ctx_.builder().CreateStore(point_tagged, pslot);
        Function* c0 = ctx_.module().getFunction("eshkol_taylor_c0");
        if (!c0) {
            auto* ft = FunctionType::get(ctx_.doubleType(), {ctx_.ptrType()}, false);
            c0 = Function::Create(ft, Function::ExternalLinkage, "eshkol_taylor_c0", &ctx_.module());
        }
        x0 = ctx_.builder().CreateCall(c0, {pslot});
    }

    // Emit the tower as unrolled straight-line SSA over the whitelist.
    TaylorMonoEmitter em(ctx_, K, param, x0);
    std::vector<Value*> series = em.emit(body);
    if (series.empty()) return nullptr;   // pattern did not match -> fall back

    if (mode == TowerMode::DERIV_N) {
        // f^(K)(x0) = K! * c[K]  (mirrors factorial_d * c[n] in eshkol_taylor_extract).
        double fact = 1.0;
        for (int i = 2; i <= K; i++) fact *= (double)i;
        Value* res = ctx_.builder().CreateFMul(ConstantFP::get(ctx_.doubleType(), fact), series[(size_t)K]);
        return tagged_.packDouble(res);
    }

    // COEFFS: build the K+1-element list c[0]..c[K] (c[0] first). The heap use
    // here is only the RETURNED Scheme list (required by the API contract); the
    // tower's working storage stayed entirely in SSA (no-heap invariant holds).
    Value* arena = getArenaPtr();
    Function* consf = mem_.getArenaAllocateConsWithHeader();
    if (!consf || !arena) return nullptr;
    Value* acc = tagged_.packNull();
    for (int k = K; k >= 0; k--) {
        Value* cell = ctx_.builder().CreateCall(consf, {arena});
        Value* car = tagged_.packDouble(series[(size_t)k]);
        ctx_.builder().CreateStore(car, cell);   // car at offset 0
        Value* cdrp = ctx_.builder().CreateGEP(ctx_.taggedValueType(), cell,
            ConstantInt::get(ctx_.int64Type(), 1));
        ctx_.builder().CreateStore(acc, cdrp);   // cdr at offset 16
        Value* cell_int = ctx_.builder().CreatePtrToInt(cell, ctx_.int64Type());
        acc = tagged_.packHeapPtr(cell_int);
    }
    return acc;
}


/**
 * @brief Shared runtime (heap-tower) implementation of `derivative-n` /
 *        `taylor`, used when tryMonomorphizedTaylor() does not apply.
 *
 * Builds a synthetic `ESHKOL_DERIVATIVE_N_OP` operation aliasing
 * `function_ast`/`point_ast` onto `taylor_op.function`/`.point` (which
 * overlaps `derivative_op.function`/`.point` field-for-field, so
 * codegenDerivativeMonolith() reads them unchanged via that alias), then
 * temporarily re-points the AD tower mode/order (`adTowerMode_`,
 * `adTowerOrder_`) so the monolith's seedForwardAndPush()/
 * popAndExtractForward() seed a heap Taylor tower of order `order_i32`
 * (fresh perturbation epoch) instead of the ordinary order-<=2 jet, and
 * extract from the returned tower. Tower mode/order are saved and restored
 * around the call so this is safe to nest.
 *
 * @param function_ast The function AST being differentiated/expanded.
 * @param point_ast The evaluation point AST.
 * @param order_i32 The Taylor order K as an LLVM i32 value (may be a runtime
 *        value, not necessarily a compile-time literal).
 * @param mode Whether to extract the K-th derivative or the full coefficient
 *        list from the tower.
 * @return The tagged result from the monolith, or a packed null if the
 *         monolith itself returned nullptr.
 */
llvm::Value* AutodiffCodegen::taylorApiCore(const eshkol_ast* function_ast,
                                            const eshkol_ast* point_ast,
                                            llvm::Value* order_i32, TowerMode mode) {
    eshkol_operations_t tmp;
    tmp.op = ESHKOL_DERIVATIVE_N_OP;
    tmp.taylor_op.function = const_cast<eshkol_ast*>(function_ast);
    tmp.taylor_op.point = const_cast<eshkol_ast*>(point_ast);
    tmp.taylor_op.order = nullptr;  // order supplied as the LLVM value below

    TowerMode saved_mode = adTowerMode_; llvm::Value* saved_order = adTowerOrder_;
    adTowerMode_ = mode; adTowerOrder_ = order_i32;
    llvm::Value* r = codegenDerivativeMonolith(&tmp);
    adTowerMode_ = saved_mode; adTowerOrder_ = saved_order;
    return r ? r : tagged_.packNull();
}

// ═══════════════════════════════════════════════════════════════════════════
// ESH-0394: the EXACT TIER for the jet/tape operators
// ═══════════════════════════════════════════════════════════════════════════
//
// `derivative-n` and `taylor` answer an exact point exactly, because they run
// the pass through the Taylor tower, whose coefficients are tagged values
// (eshkol_taylor_alloc_exact) and whose arithmetic stays exact through
// + - * / and non-negative-integer expt, demoting to f64 at the first
// transcendental. `derivative`, `gradient` and `hessian` carry a raw double per
// jet component, so they cannot represent an exact coefficient at all and used
// to answer 0.666… where `derivative-n` answers 2/3.
//
// The exact tier closes that by ROUTING THE PASS, not by changing the carrier:
// at an exact point (adExactTowerGate, a RUNTIME test below), the operator
// runs the SAME tower pass `derivative-n` runs. The contract is therefore
// exactly
//
//     (derivative f x)  ==  (derivative-n f x 1)         at an exact x
//     (hessian    f x)  ==  (derivative-n f x 2)         at an exact scalar x
//
// in value AND in exactness, with `derivative-n`/`taylor` as the oracle.
//
// Everything else is untouched: the decision is a single runtime tag test at
// the entry of one AD call, the inexact arm is the existing jet path emitted
// verbatim, and a point that is provably a double at compile time never even
// reaches the test.

/** @brief i1: may this AD pass enter the exact tier at runtime?
 *
 * Three conditions, all of which must hold:
 *   - the point is an EXACT number (int64 / bignum / rational) — the same
 *     question eshkol_taylor_seed_tagged asks before it seeds an exact tower,
 *     so codegen and seeder cannot disagree;
 *   - no forward differentiation is live (`__ad_pert_level == 0`) — a live jet
 *     means the point may carry an outer perturbation the tower would drop;
 *   - no tower pass is live (`__ad_tower_active == 0`) — a tower CAN nest as the
 *     outer pass since ESH-0412, but the two passes compose through a
 *     first-order companion series of doubles, so exactness cannot survive the
 *     composition; the exact tier declines rather than promise it;
 *   - no reverse tape is live (`__current_ad_tape == null`) — inside a gradient
 *     pass the point or a capture may be a tape node, which is a carrier
 *     interaction the exact tier declines. This is a RUNTIME test: the tape
 *     global is created for every module, so its mere existence says nothing.
 */
llvm::Value* AutodiffCodegen::adExactTowerGate(llvm::Value* point_tagged) {
    auto& b = ctx_.builder();
    llvm::Value* is_exact = adPointIsExactNumber(point_tagged);

    llvm::Value* gate = is_exact;
    if (llvm::GlobalVariable* gp = ctx_.adPertLevel()) {
        llvm::Value* lvl = b.CreateLoad(ctx_.int64Type(), gp, "xt_pert_level");
        gate = b.CreateAnd(gate,
            b.CreateICmpEQ(lvl, llvm::ConstantInt::get(ctx_.int64Type(), 0)));
    }
    if (llvm::GlobalVariable* gt = ctx_.adTowerActive()) {
        llvm::Value* dep = b.CreateLoad(ctx_.int64Type(), gt, "xt_twr_depth");
        gate = b.CreateAnd(gate,
            b.CreateICmpEQ(dep, llvm::ConstantInt::get(ctx_.int64Type(), 0)));
    }
    if (llvm::GlobalVariable* gtape = ctx_.currentAdTape()) {
        llvm::Value* tape = b.CreateLoad(ctx_.ptrType(), gtape, "xt_tape");
        gate = b.CreateAnd(gate, b.CreateICmpEQ(tape,
            llvm::ConstantPointerNull::get(llvm::PointerType::getUnqual(ctx_.context()))));
    }
    return gate;
}

// ESH-0394 (runtime-property redesign): a small return-shape scan for whether
// a differentiand's body can produce a NON-NUMBER
// (vector/list/tensor/string/hash/...). The Taylor tower this tier
// routes through has no representation for anything but a number: `derivative`
// (unlike `derivative-n`/`taylor`) is documented to support R -> R^n through
// the jet path, e.g. `(derivative (lambda (t) (vector (* t t) (* t t t))) 2)`
// answering `#(4 12)` -- and eshkol_taylor_extract_tagged's "the evaluated
// result is not a tower" fallback exists to answer a LEGITIMATE degenerate
// case (a body that is a scalar CONSTANT with respect to the seed vanishes to
// an exact 0) that is indistinguishable, from the tagged value alone, from
// "this was never a number at all". Routing the latter through the exact tier
// silently substitutes a wrong scalar 0 for the real vector/list/tensor
// result, and a caller that (correctly, for the jet path) trusts the result's
// shape and indexes into it (`vector-ref`) then reads through whatever
// bit pattern the tower left behind -- a null-pointer dereference when that
// pattern happens to be `0.0` (an all-zero bit pattern), observed as a crash
// in `tests/ad/exact_point_ad_test.esk`'s R -> R^n case once the exact tier
// stopped requiring a body whitelist.
//
// This must follow VALUE-PRODUCING positions rather than every operand. A
// scalar differentiand may legitimately build a list internally and consume
// it through fold-left; rejecting the list operand routes an exact seed back
// through the floating dual carrier and loses rational exactness (and can
// underflow a tiny rational) even though derivative-n's tower evaluates the
// same body exactly. Calls inspect the callee's declared result shape, while
// their arguments are intermediates and therefore do not determine the call's
// result shape. Sequences inspect their last value and lets their body. A
// referenced top-level helper is followed with a visited set and depth cap.
static bool adBodyMayEscapeNumber(
        const eshkol_ast_t* ast,
        const std::unordered_map<std::string, const eshkol_ast_t*>* bodies = nullptr,
        std::unordered_set<std::string>* visited = nullptr,
        int depth = 0) {
    if (!ast || depth > 16) return false;
    if (ast->type == ESHKOL_CONS) {
        return adBodyMayEscapeNumber(ast->cons_cell.car, bodies, visited, depth) ||
               adBodyMayEscapeNumber(ast->cons_cell.cdr, bodies, visited, depth);
    }
    if (ast->type != ESHKOL_OP) return false;
    const eshkol_operations_t* op = &ast->operation;
    if (op->op == ESHKOL_TENSOR_OP) return true;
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
            if (f && f->type == ESHKOL_VAR && f->variable.id) {
                static const std::unordered_set<std::string> non_numeric_ctors = {
                    "vector", "make-vector", "vector-map", "vector-copy",
                    "vector-append", "subvector", "vector-fill!",
                    "list", "list*", "cons", "append", "make-list", "list-copy",
                    "iota", "map", "filter", "sort",
                    "string", "make-string", "string-append", "substring",
                    "symbol->string", "number->string", "list->string",
                    "list->vector", "vector->list", "string->list",
                    "make-hash-table", "hash-table", "make-tensor", "tensor",
                };
                if (non_numeric_ctors.count(f->variable.id) != 0) return true;
                // A flat-index `(tensor-ref t i)` reads one element: a number,
                // or the derivative carrier stored there (ADR-0020 amendment 2).
                const bool element_read =
                    std::strcmp(f->variable.id, "tensor-ref") == 0 && op->call_op.num_vars == 2;
                if (adIsTensorValuedBuiltin(f->variable.id) && !element_read) return true;
                if (bodies && visited && depth < 8 && !visited->count(f->variable.id)) {
                    auto it = bodies->find(f->variable.id);
                    if (it != bodies->end()) {
                        visited->insert(f->variable.id);
                        if (adBodyMayEscapeNumber(it->second, bodies, visited, depth + 1)) return true;
                    }
                }
            }
            // IF/COND operands contain the alternative result expressions, so
            // every arm remains value-producing. Ordinary call operands are
            // inputs/intermediates; only the callee determines return shape.
            if (f && adBodyMayEscapeNumber(f, bodies, visited, depth)) return true;
            if (op->op == ESHKOL_IF_OP || op->op == ESHKOL_COND_OP) {
                for (uint64_t i = 0; i < op->call_op.num_vars; i++)
                    if (adBodyMayEscapeNumber(&op->call_op.variables[i], bodies, visited, depth))
                        return true;
            }
            return false;
        }
        case AstRoute::Sequence:
            return op->sequence_op.num_expressions != 0 &&
                adBodyMayEscapeNumber(
                    &op->sequence_op.expressions[op->sequence_op.num_expressions - 1],
                    bodies, visited, depth);
        case AstRoute::Let:
            return adBodyMayEscapeNumber(op->let_op.body, bodies, visited, depth);
        case AstRoute::Lambda:
            return adBodyMayEscapeNumber(op->lambda_op.body, bodies, visited, depth);
        case AstRoute::Define:
            return adBodyMayEscapeNumber(op->define_op.value, bodies, visited, depth);
        case AstRoute::OtherOperations:
            // Conservative: a form this scan has no union-access rule for is
            // not treated as escaping. The exact tier's other structural
            // checks still apply, and the jet arm is unaffected.
            return false;
        }
    }
    return false;
}

/** @brief Is this (function, point) pair eligible for the exact tier?
 *
 * Purely STRUCTURAL: does `function_ast` reach codegenDerivativeMonolith() in
 * a shape it is known to handle as ONE scalar argument, without ever escaping
 * to a non-number? Four checks, none of them a purity/arithmetic whitelist:
 *
 *  1. An INLINE lambda must have exactly one parameter; a VAR naming a
 *     top-level `(define (f p) body)` (via function_def_ast_, the same table
 *     tryMonomorphizedTaylor() uses) must resolve to exactly one parameter
 *     too, and REGARDLESS of whether a local of the same name currently
 *     shadows it: when nothing shadows it, this genuinely is what gets
 *     called, and this check cannot see whether something does. Declining
 *     the wrong arity here is not a purity concern but a real structural
 *     one -- codegenDerivativeMonolith(), when `resolve_lambda_callback_`
 *     SUCCEEDS, walks straight into the closure-CAPTURE-loading path for any
 *     resolved function of more than one parameter (`deriv_func_type->
 *     getNumParams() > 1`). That path assumes every parameter past the first
 *     is a captured free variable of a LAMBDA literal -- true for a closure,
 *     false for an ordinary multi-argument named function like
 *     `(define (g2 x y) …)` used with `gradient` on a vector point. Routing
 *     such a VAR through the exact tier emits a captures-load for a real
 *     second ARGUMENT, producing malformed IR (a null pointer threaded in
 *     for `y`) -- this is exactly the regression an earlier, over-broad
 *     version of this function introduced, caught by
 *     `tests/ad/curried_higher_order_derivative_test.esk` ("capture 'y' not
 *     found"). A VAR naming no top-level function at all is a LOCAL closure
 *     (a let-bound differentiand, a parameter, a letrec binding, ...) or one
 *     of a small FIXED set of builtin wrapper names `resolve_lambda_
 *     callback_` also resolves by spelling independent of function_def_ast_;
 *     the former is accepted (it resolves through the general-expression
 *     fallback below, the same safe one-argument closure-call ABI), the
 *     latter is accepted UNLESS it is one of the few builtin names that is
 *     not itself arity-one (`cons`, `list`, the binary operators, ...),
 *     which would hit the same captures-loading mis-fire.
 *  2. Whatever body IS in hand (the lambda's, or the resolved top-level
 *     define's) must not adBodyMayEscapeNumber(): the tower this tier routes
 *     through has no representation for anything but a NUMBER, and
 *     `derivative` (unlike `derivative-n`/`taylor`) is documented to support
 *     R -> R^n through the jet path (`(derivative (lambda (t) (vector (* t t)
 *     (* t t t))) 2)` => `#(4 12)`); routing a non-number-returning body
 *     through the tower instead silently substitutes a wrong scalar (the
 *     runtime tower's own "not a tower" fallback, needed for a LEGITIMATE
 *     degenerate case -- a body that is a constant w.r.t. the seed vanishes
 *     to an exact 0 -- and indistinguishable, from the tagged value alone,
 *     from "this was never a number"). Caught by
 *     `tests/ad/exact_point_ad_test.esk`'s R -> R^n case, which crashed
 *     (`vector-ref` dereferencing the substituted scalar's bit pattern).
 *  3. Any OTHER expression shape -- a function-call expression that COMPUTES
 *     a closure (`(mk 3)`, `(compose f g)`, …), a conditional, a let, … -- is
 *     accepted without inspecting a body at all: `resolve_lambda_callback_`
 *     has no case for these AST kinds (only LAMBDA_OP, the arithmetic-
 *     operator specials, and VAR), so it always returns null for them and
 *     codegenDerivativeMonolith() falls to the SAME general-expression
 *     fallback as an unresolved VAR, introducing no new arity- or shape-
 *     mismatch risk beyond what that fallback already carried. This also
 *     covers a differentiand reached through a runtime closure call rather
 *     than lexical nesting (e.g. `(derivative some-param pt)` where
 *     `some-param`'s body itself differentiates): that composition is
 *     exactly what the RUNTIME perturbation-level / tower-depth counters
 *     (`__ad_pert_level`, `__ad_tower_active` -- see seedForwardAndPush /
 *     adExactTowerGate) exist to get right regardless of whether the nesting
 *     is visible in this AST.
 *
 *  4. The body (and every top-level helper it calls) applies no tensor
 *     KERNEL. A tensor carries a tower through construction and element reads
 *     whole (ADR-0020 amendment 2), but the tensor kernels have a first-order
 *     f64 jet rule at most; a tower reaching one is refused by name. The jet
 *     arm computes the same derivative there, as a tensor's numbers are
 *     inexact anyway.
 *
 * Declining here costs nothing beyond the exact tier itself -- jet_arm() (the
 * operator's ordinary, always-correct path) runs exactly as it always did.
 */
bool AutodiffCodegen::adExactTowerEligible(const eshkol_ast* function_ast,
                                           const eshkol_ast* point_ast) {
    if (!function_ast || !point_ast) return false;

    if (function_ast->type == ESHKOL_OP && function_ast->operation.op == ESHKOL_LAMBDA_OP) {
        const auto& L = function_ast->operation.lambda_op;
        if (L.num_params != 1 || !L.parameters || !L.body) return false;
        if (!L.parameters[0].variable.id) return false;
        std::unordered_set<std::string> visited;
        if (adBodyMayEscapeNumber(L.body, function_def_ast_, &visited)) return false;
        std::unordered_set<std::string> kernel_visited;
        return !adAstUsesTensorOps(L.body, function_def_ast_, &kernel_visited, 0,
                                   /*kernels_only=*/true);
    }
    if (function_ast->type == ESHKOL_VAR) {
        if (!function_ast->variable.id) return false;
        const std::string name = function_ast->variable.id;
        if (function_def_ast_) {
            auto it = function_def_ast_->find(name);
            if (it != function_def_ast_->end() && it->second) {
                const eshkol_ast* def = it->second;
                if (def->type == ESHKOL_OP && def->operation.op == ESHKOL_DEFINE_OP) {
                    const auto& D = def->operation.define_op;
                    if (D.is_function) {
                        // A known top-level function: it must be arity ONE to
                        // enter here, regardless of whether a LOCAL of the same
                        // name currently shadows it -- when nothing shadows it,
                        // this genuinely is what gets called, and this check
                        // cannot see whether something does; a local that DOES
                        // shadow it simply, harmlessly, never reaches this
                        // reasoning (codegenDerivativeMonolith's OWN resolution
                        // respects the shadow independently, on both arms).
                        if (D.num_params != 1 || !D.parameters || !D.value ||
                            !D.parameters[0].variable.id)
                            return false;
                        std::unordered_set<std::string> visited{name};
                        if (adBodyMayEscapeNumber(D.value, function_def_ast_, &visited)) return false;
                        std::unordered_set<std::string> kernel_visited{name};
                        return !adAstUsesTensorOps(D.value, function_def_ast_, &kernel_visited, 0,
                                                   /*kernels_only=*/true);
                    }
                }
            }
        }
        // No top-level function of this name: `resolve_lambda_callback_`
        // resolves the rest of its VAR cases either by falling through to
        // codegenDerivativeMonolith's general-expression fallback (a LOCAL
        // closure -- a let-bound differentiand, a parameter, a letrec
        // binding, ...; the SAME one-argument closure-call ABI as any other
        // unnamed expression, so no new arity-mismatch shape), or by spelling,
        // for a small FIXED set of builtin wrapper names independent of
        // function_def_ast_ -- decline exactly the few of those that are not
        // arity-one (`cons`, `list`, the binary operators, ...); accept
        // everything else, including a builtin wrapper that IS arity-one
        // (`car`, `sin`, `sqrt`, ...).
        static const std::unordered_set<std::string> builtin_non_unary_names = {
            "+", "-", "*", "/", "<", ">", "<=", ">=", "=",
            "eq?", "eqv?", "equal?", "cons", "list",
        };
        if (builtin_non_unary_names.count(name) != 0) return false;
        return true;
    }
    return true;
}

/**
 * @brief Route an AD pass through the exact tier when its point is exact,
 *        falling back to the operator's own jet path when it is not.
 *
 * Emits, in the current block:
 *
 *     p    = <point>                      ; once, for the decision
 *     gate = adExactTowerGate(p)
 *     br gate, exact, inexact
 *   exact:    taylorApiCore(f, point, order, DERIV_N)    ; the tower pass
 *   inexact:  jet_arm()                                  ; verbatim, unchanged
 *
 * and merges the two through a tagged slot. Returns nullptr WITHOUT emitting
 * anything when the pass is not eligible, so every caller keeps its existing
 * behaviour by simply falling through.
 *
 * @param function_ast The function being differentiated.
 * @param point_ast The evaluation point.
 * @param order Tower order: 1 for a first derivative, 2 for a scalar Hessian.
 * @param jet_arm Emits the operator's existing (inexact) implementation.
 * @param what Operator name, for the log line only.
 * @return The merged tagged result, or nullptr if the route does not apply.
 */
llvm::Value* AutodiffCodegen::tryExactTowerRoute(
        const eshkol_ast* function_ast, const eshkol_ast* point_ast, int order,
        const std::function<llvm::Value*()>& jet_arm, const char* what,
        bool route_nested) {
    using namespace llvm;
    if (order < 1 || !codegen_ast_callback_) return nullptr;
    // An enclosing pass never reaches here with its tower mode set: every
    // operator clears it on entry (PassModeScope). Whether a tape, jet or tower
    // is live at RUN time is decided by adExactTowerGate.
    // A double literal is provably INEXACT: decline from the AST, before any IR
    // exists, so the commonest inexact spelling `(derivative f 0.5)` emits not
    // one instruction of this route.
    if (!route_nested && point_ast && point_ast->type == ESHKOL_DOUBLE) return nullptr;
    if (!adExactTowerEligible(function_ast, point_ast)) return nullptr;

    auto& b = ctx_.builder();
    if (!b.GetInsertBlock() || !b.GetInsertBlock()->getParent()) return nullptr;

    // Evaluate the point ONCE, here, for the decision. The exact arm below does
    // NOT re-evaluate `point_ast` -- it hands this already-computed value to
    // codegenDerivativeMonolith() via exactTierPrecomputedPoint_ instead, so a
    // point expression with a visible effect (or one that is merely expensive)
    // is exactly as safe to route through the exact tier as a bare variable:
    // nothing here depends on the point being provably pure.
    Value* praw = codegen_ast_callback_(const_cast<eshkol_ast*>(point_ast), callback_context_);
    if (!praw) return nullptr;
    Value* ptagged = nullptr;
    if (praw->getType() == ctx_.taggedValueType()) {
        ptagged = praw;
    } else if (praw->getType()->isIntegerTy()) {
        // A raw integer point is EXACT by R7RS convention.
        Value* i64v = praw->getType()->isIntegerTy(64)
                    ? praw : b.CreateSExtOrTrunc(praw, ctx_.int64Type());
        ptagged = tagged_.packInt64(i64v, /*is_exact=*/true);
    } else if (route_nested && praw->getType()->isDoubleTy()) {
        // Inexact, but the pass may still be nested: decided at run time.
        ptagged = tagged_.packDouble(praw);
    } else {
        // A raw double is provably INEXACT: the jet path is already the right
        // answer, so do not emit a decision at all.
        return nullptr;
    }

    eshkol_info("%s: exact-tier route armed (tower order %d)", what ? what : "autodiff", order);

    Function* fn = b.GetInsertBlock()->getParent();
    AllocaInst* slot;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "xt_result");
    }

    // Normalize either arm's result to a tagged value so both can merge. Every
    // arm wired to this route returns a tagged value or a raw scalar.
    //
    // An arm that returns some OTHER representation is a wiring mistake, and by
    // the time it is discovered both arms have been emitted, so there is nothing
    // to fall back to. Report it as a compile-time ERROR rather than merging a
    // packed null: an emitted error diagnostic now prevents artifact emission and
    // execution, so a mis-wired arm fails the build instead of silently
    // answering with a null where a number was asked for.
    auto to_tagged = [&](Value* v, const char* arm) -> Value* {
        if (!v) return tagged_.packNull();      // arm already reported its own failure
        if (v->getType() == ctx_.taggedValueType()) return v;
        if (v->getType()->isDoubleTy()) return tagged_.packDouble(v);
        if (v->getType()->isIntegerTy(64)) return tagged_.packInt64(v, /*is_exact=*/true);
        if (v->getType()->isIntegerTy())
            return tagged_.packInt64(b.CreateSExtOrTrunc(v, ctx_.int64Type()), /*is_exact=*/true);
        eshkol_error("%s: exact-tier %s arm produced a value that is neither tagged "
                     "nor a raw scalar; it cannot be merged with the other arm",
                     what ? what : "autodiff", arm);
        return tagged_.packNull();
    };

    Value* gate = adExactTowerGate(ptagged);
    if (route_nested) {
        // ADR-0027: a scalar pass of this operator nested inside a live
        // forward pass (or at a carrier point) is the same order-k tower pass,
        // which runs as a level of the enclosing ones.
        Value* live = adPointIsTaylor(ptagged);
        live = b.CreateOr(live, b.CreateICmpEQ(tagged_.getBaseType(tagged_.getType(ptagged)),
            ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DUAL_NUMBER)));
        if (GlobalVariable* gp = ctx_.adPertLevel())
            live = b.CreateOr(live, b.CreateICmpSGT(b.CreateLoad(ctx_.int64Type(), gp),
                                                    ConstantInt::get(ctx_.int64Type(), 0)));
        if (GlobalVariable* gt = ctx_.adTowerActive())
            live = b.CreateOr(live, b.CreateICmpSGT(b.CreateLoad(ctx_.int64Type(), gt),
                                                    ConstantInt::get(ctx_.int64Type(), 0)));
        gate = b.CreateOr(gate, b.CreateAnd(live, adPointIsScalar(ptagged)));
    }
    BasicBlock* exact_bb   = BasicBlock::Create(ctx_.context(), "xt_exact", fn);
    BasicBlock* inexact_bb = BasicBlock::Create(ctx_.context(), "xt_inexact", fn);
    BasicBlock* done_bb    = BasicBlock::Create(ctx_.context(), "xt_done", fn);
    b.CreateCondBr(gate, exact_bb, inexact_bb);

    // ── exact: the same tower pass derivative-n runs ──
    b.SetInsertPoint(exact_bb);
    Value* order_i32 = ConstantInt::get(ctx_.int32Type(), order);
    // Hand the point value already computed above straight to the monolith
    // instead of letting it re-evaluate `point_ast`: see the comment on
    // exactTierPrecomputedPoint_ (autodiff_codegen.h) and on `praw` above.
    exactTierPrecomputedPoint_ = ptagged;
    Value* exact_res = to_tagged(taylorApiCore(function_ast, point_ast, order_i32,
                                               TowerMode::DERIV_N), "exact");
    // taylorApiCore -> codegenDerivativeMonolith consumes (nulls) the override
    // on its first point read; clear it defensively too, in case that arm
    // declined before ever reaching the read (e.g. a resolution failure), so a
    // stale override can never leak into an unrelated later pass.
    exactTierPrecomputedPoint_ = nullptr;
    b.CreateStore(exact_res ? exact_res : tagged_.packNull(), slot);
    b.CreateBr(done_bb);

    // ── inexact: the operator's existing implementation, verbatim ──
    b.SetInsertPoint(inexact_bb);
    Value* jet_res = to_tagged(jet_arm(), "inexact");
    b.CreateStore(jet_res ? jet_res : tagged_.packNull(), slot);
    b.CreateBr(done_bb);

    b.SetInsertPoint(done_bb);
    return b.CreateLoad(ctx_.taggedValueType(), slot, "xt_selected");
}

/**
 * @brief Coerce a Taylor/derivative-n `order` argument value to i32.
 *
 * Handles a tagged_value (unpacks the int64 payload), a double (truncates via
 * `CreateFPToSI`), or an integer of another width (sign-extending/truncating
 * `CreateIntCast`) -- whichever representation `order` already arrived in
 * from `codegen_ast_callback_`.
 *
 * @param ctx Codegen context (for the IR builder and int32 type).
 * @param tagged Tagged-value helper used to unpack a tagged_value order.
 * @param order The raw order value in whatever type it was evaluated as.
 * @return The order as an i32 LLVM value, or nullptr if `order` is null.
 */
static llvm::Value* coerceOrderToI32(CodegenContext& ctx, TaggedValueCodegen& tagged,
                                     llvm::Value* order) {
    if (!order) return nullptr;
    if (order->getType() == ctx.taggedValueType()) order = tagged.unpackInt64(order);
    if (order->getType()->isDoubleTy()) order = ctx.builder().CreateFPToSI(order, ctx.int32Type());
    else if (order->getType()->isIntegerTy()) order = ctx.builder().CreateIntCast(order, ctx.int32Type(), true);
    return order;
}

/**
 * @brief Codegen for `(derivative-n f x k)`: the k-th derivative of `f` at `x`.
 *
 * If `k` is a literal integer, first attempts tryMonomorphizedTaylor() for a
 * no-heap unrolled expansion; otherwise (or if monomorphization declines)
 * evaluates `k` at runtime, coerces it to i32 via coerceOrderToI32(), and
 * delegates to taylorApiCore() with `TowerMode::DERIV_N`.
 *
 * @param op The `derivative-n` AST operation node (`op->taylor_op.function`,
 *           `.point`, and `.order`).
 * @return Tagged k-th-derivative value, or a packed null on missing operands
 *         or evaluation failure.
 */
llvm::Value* AutodiffCodegen::derivativeN(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    if (!op->taylor_op.function || !op->taylor_op.point || !op->taylor_op.order) {
        eshkol_error("derivative-n requires (derivative-n f x k)");
        return tagged_.packNull();
    }
    // ESH-0187: literal order K -> attempt no-heap compile-time monomorphization
    // (unrolled straight-line SSA). Falls through to the unchanged P1 runtime
    // heap-tower path when it does not apply (non-literal K, unsupported body).
    const eshkol_ast* ord_ast = op->taylor_op.order;
    if (ord_ast && ord_ast->type == ESHKOL_INT64) {
        int Klit = (int)ord_ast->int64_val;
        if (llvm::Value* mono = tryMonomorphizedTaylor(op->taylor_op.function,
                op->taylor_op.point, Klit, TowerMode::DERIV_N))
            return mono;
    }
    llvm::Value* order = coerceOrderToI32(ctx_, tagged_,
        codegen_ast_callback_(op->taylor_op.order, callback_context_));
    if (!order) { eshkol_error("derivative-n: failed to evaluate order"); return tagged_.packNull(); }
    return taylorApiCore(op->taylor_op.function, op->taylor_op.point, order, TowerMode::DERIV_N);
}

/**
 * @brief Codegen for `(taylor f x k)`: the order-k Taylor coefficient list of
 *        `f` around `x`.
 *
 * Mirrors derivativeN(): attempts tryMonomorphizedTaylor() for a literal `k`,
 * else evaluates `k` at runtime and delegates to taylorApiCore() with
 * `TowerMode::COEFFS` to build the `[c0, c1, ..., ck]` coefficient list.
 *
 * @param op The `taylor` AST operation node (`op->taylor_op.function`,
 *           `.point`, and `.order`).
 * @return Tagged Scheme list of Taylor coefficients, or a packed null on
 *         missing operands or evaluation failure.
 */
llvm::Value* AutodiffCodegen::taylorSeries(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    if (!op->taylor_op.function || !op->taylor_op.point || !op->taylor_op.order) {
        eshkol_error("taylor requires (taylor f x k)");
        return tagged_.packNull();
    }
    // ESH-0187: literal order K -> attempt no-heap compile-time monomorphization.
    const eshkol_ast* ord_ast = op->taylor_op.order;
    if (ord_ast && ord_ast->type == ESHKOL_INT64) {
        int Klit = (int)ord_ast->int64_val;
        if (llvm::Value* mono = tryMonomorphizedTaylor(op->taylor_op.function,
                op->taylor_op.point, Klit, TowerMode::COEFFS))
            return mono;
    }
    llvm::Value* order = coerceOrderToI32(ctx_, tagged_,
        codegen_ast_callback_(op->taylor_op.order, callback_context_));
    if (!order) { eshkol_error("taylor: failed to evaluate order"); return tagged_.packNull(); }
    return taylorApiCore(op->taylor_op.function, op->taylor_op.point, order, TowerMode::COEFFS);
}

/**
 * @brief Detect whether `op` is the outermost link of a pure, repeated
 *        univariate `derivative` chain (ESH-0118), e.g.
 *        `(derivative (lambda (x) (derivative (lambda (x) (f x)) x)) x0)`.
 *
 * Walks inward through nested `derivative` operations as long as each level
 * is a single-parameter lambda whose body is itself a `derivative` threading
 * that same parameter as its point. Stops (successfully) either at a lambda
 * whose body is NOT a further nested `derivative` (the base function), or at
 * a `derivative` applied directly to a named function VAR. Returns 0 (not a
 * pure chain) if any level fails to thread the parameter through unchanged —
 * the caller then leaves the whole expression on the ordinary 2-level jet
 * path, which is safe (if imprecise) for anything this doesn't recognize.
 *
 * @param op The outermost `derivative` operation node to inspect.
 * @param innermost_func Output: set to the base function AST (a lambda or a
 *        named-function VAR) at the bottom of the chain, if a chain is found.
 * @param outer_point Output: set to `op`'s own evaluation point (the point at
 *        which the whole nested expression is ultimately differentiated).
 * @return The chain depth (number of nested `derivative` levels, >= 1) if this
 *         is a pure chain, or 0 if it is not (or `op` is not a derivative op).
 */
int AutodiffCodegen::detectPureDerivChain(const eshkol_operations_t* op,
                                          const eshkol_ast** innermost_func,
                                          const eshkol_ast** outer_point) {
    if (!op || op->op != ESHKOL_DERIVATIVE_OP) return 0;
    *outer_point = op->derivative_op.point;
    const eshkol_operations_t* cur = op;
    int depth = 0;
    for (;;) {
        const eshkol_ast* fn = cur->derivative_op.function;
        if (!fn) return 0;
        // Innermost differentiates a named function directly (`named` binding).
        if (fn->type == ESHKOL_VAR) {
            depth++;
            *innermost_func = fn;
            return depth;
        }
        // Otherwise it must be a single-parameter lambda.
        if (fn->type != ESHKOL_OP || fn->operation.op != ESHKOL_LAMBDA_OP) return 0;
        if (fn->operation.lambda_op.num_params != 1) return 0;
        const eshkol_ast* params = fn->operation.lambda_op.parameters;
        const eshkol_ast* body = fn->operation.lambda_op.body;
        if (!params || !body) return 0;
        const char* pname = params[0].variable.id;
        if (!pname) return 0;
        depth++;
        // Is the lambda body itself a `derivative` threading THIS parameter?
        if (body->type == ESHKOL_OP && body->operation.op == ESHKOL_DERIVATIVE_OP) {
            const eshkol_ast* ipt = body->operation.derivative_op.point;
            if (ipt && ipt->type == ESHKOL_VAR && ipt->variable.id &&
                std::string(ipt->variable.id) == pname) {
                cur = &body->operation;   // descend one level
                continue;
            }
            // A nested derivative that does NOT thread this variable is not a
            // pure chain — leave the whole thing on the jet path (safe).
            return 0;
        }
        // Reached the base body: this lambda is the innermost function.
        *innermost_func = fn;
        return depth;
    }
}

/**
 * @brief Emit IR that computes the Hessian (matrix of second partial derivatives) of a scalar field.
 *
 * Forms the Hessian column-by-column by finite-differencing the gradient: it
 * takes the base gradient at the point, perturbs input dimension j by a small
 * epsilon, recomputes the gradient on a fresh tape, and sets
 * H[i,j] = (grad_perturbed[i] - grad_base[i]) / epsilon. Handles direct
 * llvm::Function callees and closure/REPL fallbacks for the function argument.
 *
 * @param op ESHKOL_HESSIAN_OP with hessian_op.function (scalar f) and hessian_op.point.
 * @return Tagged value wrapping an n-by-n tensor pointer (HEAP_PTR), or nullptr on error.
 */
/**
 * @brief Entry point for the `hessian` operator.
 *
 * ESH-0394: at an EXACT scalar point the Hessian is the second derivative, so
 * it takes the exact tier's order-2 tower pass and agrees with
 * `(derivative-n f x 2)` in value and in exactness. A vector point is declined
 * (its body indexes the point, and the gate accepts only an exact NUMBER) and
 * runs hessianJetPath() -- the existing forward-over-forward / matrix
 * implementation, unchanged.
 */

/**
 * @brief ADR-0027: call a field on a (possibly seeded) point for a nested
 *        vector-point operator: spread the coordinates when the field takes
 *        several arguments, otherwise pass the point whole.
 */
llvm::Value* AutodiffCodegen::emitNestedFieldCall(llvm::Function* func_ptr, llvm::Value* closure_val,
                                                  const eshkol_ast* fn_ast, uint64_t arity,
                                                  llvm::Value* point_slot, const char* what) {
    using namespace llvm;
    auto& b = ctx_.builder();
    std::vector<Value*> args;
    if (arity > 1) {
        Function* fn = b.GetInsertBlock()->getParent();
        AllocaInst* tmp;
        {
            IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
            tmp = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "nested_field_arg");
        }
        for (uint64_t p = 0; p < arity; p++) {
            b.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_element",
                FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false)),
                {point_slot, ConstantInt::get(ctx_.int64Type(), p), tmp});
            args.push_back(b.CreateLoad(ctx_.taggedValueType(), tmp));
        }
    } else {
        args.push_back(b.CreateLoad(ctx_.taggedValueType(), point_slot));
    }
    if (func_ptr) {
        resolveGradientCaptures(func_ptr, args, what, fn_ast);
        return b.CreateCall(func_ptr, args);
    }
    return closure_call_callback_(closure_val, args, what, callback_context_);
}

/**
 * @brief ADR-0027: the Hessian of a field at a vector point while a pass is
 *        live (or the point carries a carrier): H[i][j] is two nested forward
 *        passes, on coordinate i and then on coordinate j of the seeded point,
 *        each through the one seed/extract protocol, so each is a level of the
 *        enclosing passes. The result is a tensor of tagged numbers.
 */
llvm::Value* AutodiffCodegen::emitNestedHessian(llvm::Function* func_ptr, llvm::Value* closure_val,
                                                const eshkol_ast* fn_ast, uint64_t arity,
                                                llvm::Value* point_tagged) {
    using namespace llvm;
    auto& b = ctx_.builder();
    Function* fn = b.GetInsertBlock()->getParent();
    AllocaInst *pt, *p1, *p2, *el, *h, *iv, *jv, *res;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        pt = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_point");
        p1 = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_p1");
        p2 = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_p2");
        el = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_elem");
        res = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_res");
        h  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hn_matrix");
        iv = eb.CreateAlloca(ctx_.int64Type(), nullptr, "hn_i");
        jv = eb.CreateAlloca(ctx_.int64Type(), nullptr, "hn_j");
    }
    FunctionCallee elem_fn = ctx_.module().getOrInsertFunction("eshkol_ad_point_element",
        FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false));
    FunctionCallee with_fn = ctx_.module().getOrInsertFunction("eshkol_ad_point_with",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType(), ctx_.ptrType()}, false));
    b.CreateStore(point_tagged, pt);
    Value* n = b.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_length",
        FunctionType::get(ctx_.int64Type(), {ctx_.ptrType()}, false)), {pt});
    b.CreateStore(tagged_.packNull(), h);
    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), iv);
    BasicBlock* ic = BasicBlock::Create(ctx_.context(), "hn_i_cond", fn);
    BasicBlock* ib = BasicBlock::Create(ctx_.context(), "hn_i_body", fn);
    BasicBlock* jc = BasicBlock::Create(ctx_.context(), "hn_j_cond", fn);
    BasicBlock* jb = BasicBlock::Create(ctx_.context(), "hn_j_body", fn);
    BasicBlock* inext = BasicBlock::Create(ctx_.context(), "hn_i_next", fn);
    BasicBlock* done = BasicBlock::Create(ctx_.context(), "hn_done", fn);
    b.CreateBr(ic);
    b.SetInsertPoint(ic);
    b.CreateCondBr(b.CreateICmpSLT(b.CreateLoad(ctx_.int64Type(), iv), n), ib, done);
    b.SetInsertPoint(ib);
    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jv);
    b.CreateBr(jc);
    b.SetInsertPoint(jc);
    b.CreateCondBr(b.CreateICmpSLT(b.CreateLoad(ctx_.int64Type(), jv), n), jb, inext);
    b.SetInsertPoint(jb);
    {
        Value* i = b.CreateLoad(ctx_.int64Type(), iv);
        Value* j = b.CreateLoad(ctx_.int64Type(), jv);
        // outer pass on coordinate i
        b.CreateCall(elem_fn, {pt, i, el});
        Value* la = nullptr;
        Value* sa = seedForwardAndPush(b.CreateLoad(ctx_.taggedValueType(), el), &la);
        b.CreateStore(sa, el);
        b.CreateCall(with_fn, {getArenaPtr(), pt, i, el, p1});
        // inner pass on coordinate j of the seeded point
        b.CreateCall(elem_fn, {p1, j, el});
        Value* lb = nullptr;
        Value* sb = seedForwardAndPush(b.CreateLoad(ctx_.taggedValueType(), el), &lb);
        b.CreateStore(sb, el);
        b.CreateCall(with_fn, {getArenaPtr(), p1, j, el, p2});
        Value* out = emitNestedFieldCall(func_ptr, closure_val, fn_ast, arity, p2, "hessian-nested");
        Value* rb = popAndExtractForward(out, lb);
        Value* ra = popAndExtractForward(rb, la);
        b.CreateStore(ra, res);
        b.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_matrix_store",
            FunctionType::get(ctx_.voidType(),
                {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(),
                 ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false)),
            {getArenaPtr(), h, n, n, b.CreateLoad(ctx_.int64Type(), iv),
             b.CreateLoad(ctx_.int64Type(), jv), res});
        b.CreateStore(b.CreateAdd(b.CreateLoad(ctx_.int64Type(), jv),
                                  ConstantInt::get(ctx_.int64Type(), 1)), jv);
        b.CreateBr(jc);
    }
    b.SetInsertPoint(inext);
    b.CreateStore(b.CreateAdd(b.CreateLoad(ctx_.int64Type(), iv),
                              ConstantInt::get(ctx_.int64Type(), 1)), iv);
    b.CreateBr(ic);
    b.SetInsertPoint(done);
    return b.CreateLoad(ctx_.taggedValueType(), h, "hn_result");
}


/**
 * @brief ADR-0057: is a differentiation pass live here, or does the point
 *        carry a carrier of one?
 *
 * The one predicate every vector-point operator consults before it chooses the
 * reverse tape: the tape stores a raw double per node, so it can represent
 * neither an enclosing forward perturbation nor a carrier inside the point.
 */
llvm::Value* AutodiffCodegen::emitPassLiveAt(llvm::Value* point_tagged) {
    using namespace llvm;
    auto& b = ctx_.builder();
    Function* fn = b.GetInsertBlock()->getParent();
    AllocaInst* slot;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "live_point");
    }
    b.CreateStore(point_tagged, slot);
    Value* live = b.CreateICmpNE(b.CreateCall(ctx_.module().getOrInsertFunction(
            "eshkol_ad_point_has_carrier",
            FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false)), {slot}),
        ConstantInt::get(ctx_.int32Type(), 0));
    if (GlobalVariable* gp = ctx_.adPertLevel())
        live = b.CreateOr(live, b.CreateICmpSGT(b.CreateLoad(ctx_.int64Type(), gp),
                                                ConstantInt::get(ctx_.int64Type(), 0)));
    if (GlobalVariable* gt = ctx_.adTowerActive())
        live = b.CreateOr(live, b.CreateICmpSGT(b.CreateLoad(ctx_.int64Type(), gt),
                                                ConstantInt::get(ctx_.int64Type(), 0)));
    return live;
}

/**
 * @brief ADR-0057: the gradient of a scalar field at a collection point,
 *        computed as forward columns.
 *
 * Component j is one forward pass on coordinate j of the point, seeded and
 * extracted through the shared protocol (seedForwardAndPush /
 * popAndExtractForward), so it runs as a level of every enclosing pass and the
 * component keeps their perturbations. This is the route `jacobian` and the
 * nested `hessian` already take; `gradient` takes it whenever emitPassLiveAt
 * holds, because the reverse tape cannot carry what an enclosing pass needs.
 * The result is a rank-1 tensor of tagged numbers.
 */
llvm::Value* AutodiffCodegen::emitForwardColumnGradient(llvm::Function* func_ptr,
                                                        llvm::Value* closure_val,
                                                        const eshkol_ast* fn_ast,
                                                        uint64_t arity,
                                                        llvm::Value* point_tagged) {
    using namespace llvm;
    auto& b = ctx_.builder();
    Function* fn = b.GetInsertBlock()->getParent();
    AllocaInst *pt, *p1, *el, *col, *g, *jv;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        pt  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fc_point");
        p1  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fc_seeded_point");
        el  = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fc_elem");
        col = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fc_component");
        g   = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "fc_gradient");
        jv  = eb.CreateAlloca(ctx_.int64Type(), nullptr, "fc_j");
    }
    FunctionCallee elem_fn = ctx_.module().getOrInsertFunction("eshkol_ad_point_element",
        FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType()}, false));
    FunctionCallee with_fn = ctx_.module().getOrInsertFunction("eshkol_ad_point_with",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.ptrType(), ctx_.ptrType()}, false));
    FunctionCallee store_fn = ctx_.module().getOrInsertFunction("eshkol_ad_gradient_store_component",
        FunctionType::get(ctx_.voidType(),
            {ctx_.ptrType(), ctx_.ptrType(), ctx_.int64Type(), ctx_.int64Type(), ctx_.ptrType()}, false));
    b.CreateStore(point_tagged, pt);
    Value* n = b.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_length",
        FunctionType::get(ctx_.int64Type(), {ctx_.ptrType()}, false)), {pt});
    b.CreateStore(tagged_.packNull(), g);
    b.CreateStore(ConstantInt::get(ctx_.int64Type(), 0), jv);
    BasicBlock* cond = BasicBlock::Create(ctx_.context(), "fc_cond", fn);
    BasicBlock* body = BasicBlock::Create(ctx_.context(), "fc_body", fn);
    BasicBlock* done = BasicBlock::Create(ctx_.context(), "fc_done", fn);
    b.CreateBr(cond);
    b.SetInsertPoint(cond);
    b.CreateCondBr(b.CreateICmpSLT(b.CreateLoad(ctx_.int64Type(), jv), n), body, done);
    b.SetInsertPoint(body);
    {
        Value* j = b.CreateLoad(ctx_.int64Type(), jv);
        b.CreateCall(elem_fn, {pt, j, el});
        Value* level = nullptr;
        Value* seeded = seedForwardAndPush(b.CreateLoad(ctx_.taggedValueType(), el), &level);
        b.CreateStore(seeded, el);
        b.CreateCall(with_fn, {getArenaPtr(), pt, j, el, p1});
        Value* out = emitNestedFieldCall(func_ptr, closure_val, fn_ast, arity, p1,
                                         "gradient-forward-columns");
        b.CreateStore(popAndExtractForward(out, level), col);
        b.CreateCall(store_fn, {getArenaPtr(), g, n, b.CreateLoad(ctx_.int64Type(), jv), col});
        b.CreateStore(b.CreateAdd(b.CreateLoad(ctx_.int64Type(), jv),
                                  ConstantInt::get(ctx_.int64Type(), 1)), jv);
        b.CreateBr(cond);
    }
    b.SetInsertPoint(done);
    return b.CreateLoad(ctx_.taggedValueType(), g, "fc_result");
}

llvm::Value* AutodiffCodegen::hessian(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    if (op && op->hessian_op.function && op->hessian_op.point) {
        if (llvm::Value* exact = tryExactTowerRoute(
                op->hessian_op.function, op->hessian_op.point, /*order=*/2,
                [&]() { return hessianJetPath(op); }, "hessian",
                /*route_nested=*/true))
            return exact;
    }
    return hessianJetPath(op);
}

llvm::Value* AutodiffCodegen::hessianJetPath(const eshkol_operations_t* op) {
    using namespace llvm;
    if (!op->hessian_op.function || !op->hessian_op.point) {
        eshkol_error("Invalid hessian operation");
        return nullptr;
    }
    
    eshkol_info("Computing Hessian matrix (second derivatives)");
    
    // CRITICAL FIX: Must null-check before dyn_cast to avoid LLVM assertion
    Value* func = resolve_lambda_callback_(op->hessian_op.function, 0, callback_context_);
    Function* func_ptr = func ? dyn_cast<Function>(func) : nullptr;

    // Closure fallback: handle top-level (define f (lambda ...)) and REPL closures
    Value* hessian_closure_val = nullptr;
    if (!func_ptr) {
        const eshkol_ast_t* func_ast = op->hessian_op.function;
        if (func_ast && func_ast->type == ESHKOL_VAR) {
            std::string func_name = func_ast->variable.id;
            Value* var_value = nullptr;
            auto lit = symbol_table_->find(func_name);
            if (lit != symbol_table_->end() && lit->second) var_value = lit->second;
            if (!var_value) {
                auto git = global_symbol_table_->find(func_name);
                if (git != global_symbol_table_->end() && git->second) var_value = git->second;
            }
            if (!var_value && repl_mode_enabled_ && *repl_mode_enabled_) {
                std::lock_guard<std::mutex> lock(*repl_mutex_);
                auto repl_it = repl_symbol_addresses_->find(func_name);
                if (repl_it != repl_symbol_addresses_->end()) {
                    GlobalVariable* gv = ctx_.module().getGlobalVariable(func_name);
                    if (!gv) {
                        gv = new GlobalVariable(ctx_.module(), ctx_.taggedValueType(), false,
                                                GlobalValue::ExternalLinkage, nullptr, func_name);
                    }
                    var_value = gv;
                }
            }
            if (var_value) {
                if (isa<GlobalVariable>(var_value)) {
                    GlobalVariable* gv = cast<GlobalVariable>(var_value);
                    if (gv->getParent() != &ctx_.module()) {
                        GlobalVariable* cur_gv = ctx_.module().getGlobalVariable(gv->getName());
                        if (!cur_gv) cur_gv = new GlobalVariable(ctx_.module(), gv->getValueType(), false,
                                                                  GlobalValue::ExternalLinkage, nullptr, gv->getName());
                        gv = cur_gv;
                    }
                    hessian_closure_val = ctx_.builder().CreateLoad(gv->getValueType(), gv);
                } else if (isa<AllocaInst>(var_value)) {
                    hessian_closure_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value);
                } else if (var_value->getType() == ctx_.taggedValueType()) {
                    hessian_closure_val = var_value;
                } else if (isa<Argument>(var_value)) {
                    hessian_closure_val = var_value->getType()->isPointerTy()
                        ? ctx_.builder().CreateLoad(ctx_.taggedValueType(), var_value)
                        : var_value;
                }
            }
        }
        // A name with no storage binding of its own -- a named-let procedure,
        // which resolve_lambda_callback_ leaves to its closure value --
        // evaluates through the ordinary expression codegen.
        if (!hessian_closure_val && func_ast && func_ast->type == ESHKOL_VAR) {
            hessian_closure_val = resolveDifferentiandClosure(func_ast, "hessian");
        }
        if (!hessian_closure_val) {
            eshkol_error("Failed to resolve function for Hessian computation");
            return nullptr;
        }
    }
    
    Value* typed_raw_ = codegen_ast_callback_(op->hessian_op.point, callback_context_);
    if (!typed_raw_) {
        eshkol_error("Failed to evaluate Hessian point");
        return nullptr;
    }

    // ── SCALAR HESSIAN ──────────────────────────────────────────────────
    //
    // For f: R → R, the Hessian is the scalar f''(x). Detect scalar input
    // at the AST level (not runtime — avoids the tensor dispatch entirely)
    // and compute via the three-point central difference formula on f
    // itself:
    //
    //   f''(x) = (f(x+h) - 2f(x) + f(x-h)) / h²
    //
    // This uses THREE exact function evaluations and is O(h²) accurate.
    // It's the same formula the VM uses (case 752) and matches the LLVM
    // gradient's approach of using central differences for partials.
    //
    // A future upgrade path is nested dual numbers (dual-of-dual) for
    // machine-precision second derivatives, but central differences are
    // the current architectural baseline for second-order ops.
    //
    // Classify the differentiation POINT: scalar (f: R→R) vs collection
    // (f: R^n→R). This CANNOT be read off the AST node kind alone — a VARIABLE,
    // a general call, or a (the …) wrapper can hold EITHER a scalar or a
    // vector/list at runtime. So decide the PROVABLE cases at compile time and
    // defer the AMBIGUOUS ones to a RUNTIME check on the evaluated value's tag,
    // exactly as gradient() does with rt_point_is_scalar (#339). Previously a VAR
    // bound to a vector was hard-classified scalar; the vector pointer was then
    // read as a double and f was called with a scalar where it expected a vector
    // → SIGSEGV. The identical point written as a #(…) literal or an inline
    // (vector …) already worked because those are provable COLLECTIONS at the AST
    // level — the divergence was the AST-kind test, not the value.
    const eshkol_ast_t* hpoint = op->hessian_op.point;
    bool hess_ast_collection = (hpoint->type == ESHKOL_TENSOR);
    // ESH-0095: a (tensor …) op is a collection point, not a scalar.
    if (hpoint->type == ESHKOL_OP && hpoint->operation.op == ESHKOL_TENSOR_OP)
        hess_ast_collection = true;
    if (hpoint->type == ESHKOL_OP && hpoint->operation.op == ESHKOL_CALL_OP &&
        hpoint->operation.call_op.func &&
        hpoint->operation.call_op.func->type == ESHKOL_VAR) {
        const char* fn = hpoint->operation.call_op.func->variable.id;
        if (fn && (std::strcmp(fn, "vector") == 0 || std::strcmp(fn, "list") == 0))
            hess_ast_collection = true;
    }
    // Provably scalar: a numeric literal, or a point the callback already lowered
    // to a raw double / raw int (a pure scalar expression). Everything else that
    // is not a provable collection — VAR, general call, general op, (the …) — is
    // decided at runtime.
    // Only a PROVABLY scalar point short-circuits the runtime dispatch: a numeric
    // literal, or a value the callback already lowered to a raw double. An i64
    // value is NOT provably scalar — a VAR/call/(the …) point bound to a vector
    // evaluates to a pointer-as-int64, and hard-classifying it scalar here read
    // that pointer as a double and returned 0 (hessian/laplacian at a VAR-bound
    // vector point). Defer every i64/ambiguous case to the runtime tag check
    // below, exactly as gradient() does. (#320-followup)
    bool hess_ast_scalar_lit =
        (hpoint->type == ESHKOL_INT64 || hpoint->type == ESHKOL_DOUBLE) ||
        typed_raw_->getType()->isDoubleTy();
    // A statically-known MULTI-parameter loss (arity > 1) can only be
    // differentiated at a COLLECTION point — its N coordinates unpacked into N
    // scalar args — never at a scalar. Emitting the 1-arg scalar path for it
    // would be invalid IR ("Incorrect number of arguments passed to called
    // function"), so such a loss must skip the scalar dispatch and go straight to
    // the vector/multi-param path. (This also FIXES multi-param Hessian at a VAR
    // point, which the old AST-kind test mis-sent to the invalid 1-arg scalar
    // path.)
    uint64_t hess_known_arity = 0;
    if (func_ptr && function_arity_table_) {
        std::string akey = func_ptr->getName().str();
        auto arv = akey.rfind("__rv");
        if (arv != std::string::npos && arv + 4 < akey.size() &&
            akey.find_first_not_of("0123456789", arv + 4) == std::string::npos)
            akey.erase(arv);
        auto ait = function_arity_table_->find(akey);
        if (ait != function_arity_table_->end()) hess_known_arity = ait->second;
        hess_known_arity = adResolveValueArity(func_ptr, hess_known_arity);
    }
    bool hess_multi_param = (hess_known_arity > 1);
    bool hess_rt_dispatch =
        !hess_ast_collection && !hess_ast_scalar_lit && !hess_multi_param;

    // Runtime-dispatch plumbing (only used when hess_rt_dispatch): a result slot
    // and a common exit block into which BOTH the scalar and the vector/tensor
    // computations store their tagged result. hess_vec_entry_bb is the block the
    // not-scalar runtime edge falls into (the head of the vector/tensor path).
    llvm::AllocaInst* hess_rt_slot = nullptr;
    llvm::BasicBlock* hess_rt_done = nullptr;
    llvm::BasicBlock* hess_vec_entry_bb = nullptr;
    {
        // provably scalar (and not a known multi-param loss) → scalar path
        bool do_scalar = hess_ast_scalar_lit && !hess_multi_param;

        if (hess_rt_dispatch) {
            Function* cur = ctx_.builder().GetInsertBlock()->getParent();
            Value* rt_tagged;
            if (typed_raw_->getType() == ctx_.taggedValueType())      rt_tagged = typed_raw_;
            else if (typed_raw_->getType()->isDoubleTy())             rt_tagged = tagged_.packDouble(typed_raw_);
            else if (typed_raw_->getType()->isIntegerTy(64))          rt_tagged = tagged_.packInt64(typed_raw_, true);
            else                                                      rt_tagged = typed_raw_;
            // ESH-0393: this enumerated DOUBLE/INT64/DUAL_NUMBER, so a
            // HEAP-tagged exact rational or bignum — an ordinary scalar point —
            // failed the test and was routed into the vector/tensor path, which
            // dereferenced the rational object as a tensor (SIGSEGV on
            // `(hessian f 1/3)`). Ask the one authority instead.
            Value* rt_is_scalar = adPointIsScalar(rt_tagged);

            llvm::IRBuilder<> eb(&cur->getEntryBlock(), cur->getEntryBlock().begin());
            hess_rt_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hess_rt_result");
            hess_rt_done = BasicBlock::Create(ctx_.context(), "hess_rt_done", cur);
            BasicBlock* hess_scalar_bb = BasicBlock::Create(ctx_.context(), "hess_rt_scalar", cur);
            hess_vec_entry_bb = BasicBlock::Create(ctx_.context(), "hess_rt_vector", cur);
            ctx_.builder().CreateCondBr(rt_is_scalar, hess_scalar_bb, hess_vec_entry_bb);
            ctx_.builder().SetInsertPoint(hess_scalar_bb);
            do_scalar = true;
        }

        if (do_scalar) {
            eshkol_info("Hessian: scalar input detected, using f''(x) formula");

            // Try to get a direct Function* for scalar hessian (avoids PHI issues with repeated calls).
            // If not available (REPL closure), fall back to closure_call_callback_.
            Function* scalar_func_ptr = nullptr;
            if (func_ptr) {
                Value* func_val2 = resolve_lambda_callback_(op->hessian_op.function, 1, callback_context_);
                scalar_func_ptr = func_val2 ? dyn_cast<Function>(func_val2) : nullptr;
                if (!scalar_func_ptr) {
                    eshkol_error("Failed to resolve function for scalar Hessian");
                    return nullptr;
                }
            }
            // If !func_ptr, scalar_func_ptr stays nullptr and hessian_closure_val is used below.

            // Get the scalar point value as a double. ESH-0393: the tagged case
            // used to select between SIToFP (INT64) and unpackDouble (assumed
            // DOUBLE), which reads a HEAP-tagged exact rational/bignum point as
            // its own pointer bits. adPointToDouble classifies by runtime tag.
            Value* x = adPointToDouble(typed_raw_, "hessian");

            // EXACT f''(x) via forward-over-forward AD: seed BOTH perturbation
            // slots on the single input, x_jet = {x, 1, 1, 0}. Then
            //   f(x_jet) = f(x) + f'(x)(e1+e2) + f''(x) e1e2
            // and the mixed (e1e2) component IS f''(x) — no finite-difference
            // step, machine precision.
            Value* one = ConstantFP::get(ctx_.doubleType(), 1.0);
            Value* zero = ConstantFP::get(ctx_.doubleType(), 0.0);
            Value* x_jet = packDualToTagged(makeDual4(ctx_, x, one, one, zero));

            Value* fres;
            if (scalar_func_ptr) {
                // A lambda with free variables is lowered with one EXTRA
                // pointer parameter per capture, appended after its user
                // arguments, and every caller must reconstruct them. This arm
                // passed the seeded jet ALONE, so any capturing differentiand
                // — the ordinary case of a lambda closing over its enclosing
                // function's parameters, e.g.
                //     (define (hwrap q) (hessian (lambda (t) (* q t t t)) 2.0))
                // — emitted a call whose arity disagreed with the callee and
                // failed LLVM module verification ("Incorrect number of
                // arguments passed to called function"). Every other AD call
                // site in this file already goes through the shared resolver
                // (resolveGradientCaptures / loadCapturesForAutodiff); this one
                // now does too. The call is a no-op when the callee has no
                // captures, so the non-capturing scalar Hessian is unchanged.
                std::vector<Value*> scalar_hess_args{x_jet};
                resolveGradientCaptures(scalar_func_ptr, scalar_hess_args, "hessian-scalar", op->hessian_op.function);
                fres = ctx_.builder().CreateCall(scalar_func_ptr, scalar_hess_args);
            } else {
                fres = closure_call_callback_(hessian_closure_val, {x_jet}, "hessian-scalar", callback_context_);
            }

            Value* fres_dual = safeUnpackDualFromTagged(fres);
            Value* result = dualField(ctx_, fres_dual, 3);   // f''(x) = mixed term
            Value* hess_scalar_res = tagged_.packDouble(result);
            if (hess_rt_dispatch) {
                ctx_.builder().CreateStore(hess_scalar_res, hess_rt_slot);
                ctx_.builder().CreateBr(hess_rt_done);
            } else {
                return hess_scalar_res;
            }
        }
    }

    // On the not-scalar runtime edge, resume in the vector/tensor entry block.
    if (hess_rt_dispatch)
        ctx_.builder().SetInsertPoint(hess_vec_entry_bb);

    // ── VECTOR/TENSOR HESSIAN ───────────────────────────────────────────

    // Get arena for OALR-compliant tensor allocation
    Value* arena_ptr = ctx_.currentArena();

    // Get current function for basic blocks
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Convert TypedValue to tagged_value.
    // ESH-0095: codegen returns raw ptr-as-int64 for a tensor LITERAL (#(...))
    // but a tagged value for a (tensor ...) op and for (vector ...)/(list ...).
    // Mirror the gradient path's robust dispatch instead of unconditionally
    // calling unpackInt64 on a possibly-raw i64 (which mis-read the pointer and
    // led to the tensor-point SIGSEGV).
    Value* vector_val;
    if (typed_raw_->getType() == ctx_.taggedValueType()) {
        vector_val = typed_raw_; // already tagged (tensor-op / vector / list)
    } else if (typed_raw_->getType()->isIntegerTy(64) &&
               op->hessian_op.point->type == ESHKOL_TENSOR) {
        // Tensor literal: ptr-as-int64 → wrap as HEAP_PTR for subtype dispatch.
        vector_val = tagged_.packPtr(typed_raw_, ESHKOL_VALUE_HEAP_PTR);
    } else if (typed_raw_->getType()->isIntegerTy(64)) {
        vector_val = tagged_.packInt64(typed_raw_, true);
    } else if (typed_raw_->getType()->isDoubleTy()) {
        vector_val = tagged_.packDouble(typed_raw_);
    } else {
        vector_val = tagged_.packInt64(typed_raw_, true);
    }

    // ── ADR-0027: a Hessian nested in a live pass ─────────────────────────
    // The jets below seed e1/e2 themselves, which an enclosing pass already
    // owns. While a pass is live, or when the point carries a carrier, every
    // entry is two nested forward passes through the one protocol instead.
    llvm::AllocaInst* hn_slot;
    BasicBlock* hn_done;
    {
        Function* hn_fn = ctx_.builder().GetInsertBlock()->getParent();
        llvm::IRBuilder<> eb(&hn_fn->getEntryBlock(), hn_fn->getEntryBlock().begin());
        hn_slot = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hess_nested_result");
        AllocaInst* hn_pt = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hess_nested_point");
        hn_done = BasicBlock::Create(ctx_.context(), "hess_nested_done", hn_fn);
        BasicBlock* hn_bb = BasicBlock::Create(ctx_.context(), "hess_nested", hn_fn);
        BasicBlock* hn_cont = BasicBlock::Create(ctx_.context(), "hess_not_nested", hn_fn);
        ctx_.builder().CreateStore(vector_val, hn_pt);
        Value* live = ctx_.builder().CreateICmpNE(ctx_.builder().CreateCall(
            ctx_.module().getOrInsertFunction("eshkol_ad_point_has_carrier",
                FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false)), {hn_pt}),
            ConstantInt::get(ctx_.int32Type(), 0));
        if (GlobalVariable* gp = ctx_.adPertLevel())
            live = ctx_.builder().CreateOr(live, ctx_.builder().CreateICmpSGT(
                ctx_.builder().CreateLoad(ctx_.int64Type(), gp), ConstantInt::get(ctx_.int64Type(), 0)));
        if (GlobalVariable* gt = ctx_.adTowerActive())
            live = ctx_.builder().CreateOr(live, ctx_.builder().CreateICmpSGT(
                ctx_.builder().CreateLoad(ctx_.int64Type(), gt), ConstantInt::get(ctx_.int64Type(), 0)));
        ctx_.builder().CreateCondBr(live, hn_bb, hn_cont);
        ctx_.builder().SetInsertPoint(hn_bb);
        uint64_t hn_arity = func_ptr ? adResolveValueArity(func_ptr, 0) : 1;
        Value* hn_res = emitNestedHessian(func_ptr, hessian_closure_val, op->hessian_op.function,
                                          hn_arity, vector_val);
        ctx_.builder().CreateStore(hn_res, hn_slot);
        ctx_.builder().CreateBr(hn_done);
        ctx_.builder().SetInsertPoint(hn_cont);
    }

    // ── MULTI-PARAMETER HESSIAN via exact forward-over-forward AD ───────
    // A multi-parameter scalar function f(x,y,…) cannot go through the
    // reverse-mode AD-node tensor path: that passes AD nodes as separate
    // CALLABLE args, which crashes function dispatch (same reason gradient
    // uses forward-mode for multi-param). Instead compute the N×N Hessian
    // numerically — central differences call f with plain double args, which
    // is crash-free and exact for the quadratic forms in the AD test suite.
    // This also fixes laplacian (trace of Hessian) and is reused below.
    {
        uint64_t hess_mp_arity = 0;
        if (func_ptr && function_arity_table_) {
            std::string key = func_ptr->getName().str();
            auto rv_pos = key.rfind("__rv");
            if (rv_pos != std::string::npos && rv_pos + 4 < key.size() &&
                key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
                key.erase(rv_pos);
            }
            auto it = function_arity_table_->find(key);
            if (it != function_arity_table_->end()) hess_mp_arity = it->second;
            hess_mp_arity = adResolveValueArity(func_ptr, hess_mp_arity);
        }
        if (func_ptr && hess_mp_arity > 1) {
            const uint64_t N = hess_mp_arity;
            Value* mp_arena = ctx_.currentArena();

            // Extract the N input coordinates as plain doubles (vector/list/tensor).
            Function* mp_fn = ctx_.builder().GetInsertBlock()->getParent();
            llvm::IRBuilder<> mpEntry(&mp_fn->getEntryBlock(), mp_fn->getEntryBlock().begin());
            Value* mp_in_slot = mpEntry.CreateAlloca(ctx_.taggedValueType(), nullptr, "hess_mp_in");
            ctx_.builder().CreateStore(vector_val, mp_in_slot);
            Value* mp_dbls = ctx_.builder().CreateCall(mem_.getArenaAllocate(),
                {mp_arena, ConstantInt::get(ctx_.int64Type(), (int64_t)(N * sizeof(double)))});
            Value* mp_dbls_p = ctx_.builder().CreatePointerCast(mp_dbls, PointerType::getUnqual(ctx_.context()));
            llvm::Function* extr = ctx_.module().getFunction("eshkol_ad_extract_doubles");
            if (!extr) {
                llvm::FunctionType* et = llvm::FunctionType::get(ctx_.int64Type(),
                    {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy(), ctx_.int64Type()}, false);
                extr = llvm::Function::Create(et, llvm::Function::ExternalLinkage,
                    "eshkol_ad_extract_doubles", &ctx_.module());
            }
            ctx_.builder().CreateCall(extr,
                {mp_in_slot, mp_dbls_p, ConstantInt::get(ctx_.int64Type(), (int64_t)N)});

            std::vector<Value*> base(N);
            for (uint64_t k = 0; k < N; k++) {
                base[k] = ctx_.builder().CreateLoad(ctx_.doubleType(),
                    ctx_.builder().CreateGEP(ctx_.doubleType(), mp_dbls_p,
                        ConstantInt::get(ctx_.int64Type(), (int64_t)k)));
            }
            Value* one = ConstantFP::get(ctx_.doubleType(), 1.0);
            Value* zerod = ConstantFP::get(ctx_.doubleType(), 0.0);

            // EXACT mixed partial d^2 f / d x_i d x_j via forward-over-forward
            // AD: seed perturbation e1 on argument i and e2 on argument j (both
            // on argument i when i==j), evaluate f ONCE on the 4-component jets,
            // and read the mixed (e1e2) component of the result. No finite
            // differences -> off-diagonals of separable functions are EXACTLY 0.
            auto evalDual2 = [&](uint64_t i, uint64_t j) -> Value* {
                std::vector<Value*> args;
                args.reserve(N);
                for (uint64_t p = 0; p < N; p++) {
                    Value* d1 = (p == i) ? one : zerod;
                    Value* d2 = (p == j) ? one : zerod;
                    args.push_back(packDualToTagged(makeDual4(ctx_, base[p], d1, d2, zerod)));
                }
                resolveGradientCaptures(func_ptr, args, "hessian-ad", op->hessian_op.function);
                Value* r = ctx_.builder().CreateCall(func_ptr, args);
                Value* rd = safeUnpackDualFromTagged(r);
                return dualField(ctx_, rd, 3);   // mixed second-order term
            };

            // Result N×N tensor.
            Value* mp_res = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {mp_arena});
            Value* mp_dims = ctx_.builder().CreateCall(mem_.getArenaAllocate(),
                {mp_arena, ConstantInt::get(ctx_.int64Type(), (int64_t)(2 * sizeof(uint64_t)))});
            Value* mp_dims_p = ctx_.builder().CreatePointerCast(mp_dims, PointerType::getUnqual(ctx_.context()));
            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), (int64_t)N), mp_dims_p);
            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), (int64_t)N),
                ctx_.builder().CreateGEP(ctx_.int64Type(), mp_dims_p, ConstantInt::get(ctx_.int64Type(), 1)));
            ctx_.builder().CreateStore(mp_dims_p, ctx_.builder().CreateStructGEP(ctx_.tensorType(), mp_res, 0));
            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 2),
                ctx_.builder().CreateStructGEP(ctx_.tensorType(), mp_res, 1));
            ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), (int64_t)(N * N)),
                ctx_.builder().CreateStructGEP(ctx_.tensorType(), mp_res, 3));
            Value* mp_elems = ctx_.builder().CreateCall(mem_.getArenaAllocate(),
                {mp_arena, ConstantInt::get(ctx_.int64Type(), (int64_t)(N * N * sizeof(int64_t)))});
            Value* mp_elems_p = ctx_.builder().CreatePointerCast(mp_elems, PointerType::getUnqual(ctx_.context()));
            ctx_.builder().CreateStore(mp_elems_p, ctx_.builder().CreateStructGEP(ctx_.tensorType(), mp_res, 2));

            for (uint64_t i = 0; i < N; i++) {
                for (uint64_t j = 0; j < N; j++) {
                    Value* hij = evalDual2(i, j);
                    Value* bits = ctx_.builder().CreateBitCast(hij, ctx_.int64Type());
                    ctx_.builder().CreateStore(bits,
                        ctx_.builder().CreateGEP(ctx_.int64Type(), mp_elems_p,
                            ConstantInt::get(ctx_.int64Type(), (int64_t)(i * N + j))));
                }
            }
            Value* mp_int = ctx_.builder().CreatePtrToInt(mp_res, ctx_.int64Type());
            Value* hess_mp_ret = tagged_.packPtr(mp_int, ESHKOL_VALUE_HEAP_PTR);
            ctx_.builder().CreateStore(hess_mp_ret, hn_slot);
            ctx_.builder().CreateBr(hn_done);
            ctx_.builder().SetInsertPoint(hn_done);
            hess_mp_ret = ctx_.builder().CreateLoad(ctx_.taggedValueType(), hn_slot);
            if (hess_rt_dispatch) {
                ctx_.builder().CreateStore(hess_mp_ret, hess_rt_slot);
                ctx_.builder().CreateBr(hess_rt_done);
                ctx_.builder().SetInsertPoint(hess_rt_done);
                return ctx_.builder().CreateLoad(ctx_.taggedValueType(), hess_rt_slot);
            }
            return hess_mp_ret;
        }
    }

    Value* input_type = tagged_.getType(vector_val);
    Value* input_base_type = tagged_.getBaseType(input_type);

    // M1 CONSOLIDATION: Check for both HEAP_PTR (consolidated) and legacy VECTOR_PTR
    Value* hess_is_heap_ptr = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* hess_is_legacy_vector = ctx_.builder().CreateICmpEQ(input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    BasicBlock* hess_heap_dispatch = BasicBlock::Create(ctx_.context(), "hess_heap_dispatch", current_func);
    BasicBlock* hess_check_legacy = BasicBlock::Create(ctx_.context(), "hess_check_legacy", current_func);
    BasicBlock* hess_check_cons = BasicBlock::Create(ctx_.context(), "hess_check_cons", current_func);
    BasicBlock* hess_list_to_svec = BasicBlock::Create(ctx_.context(), "hess_list_to_svec", current_func);
    BasicBlock* hess_scheme_vector_input = BasicBlock::Create(ctx_.context(), "hess_scheme_vector", current_func);
    BasicBlock* hess_tensor_input = BasicBlock::Create(ctx_.context(), "hess_tensor_input", current_func);
    BasicBlock* hess_merge_input = BasicBlock::Create(ctx_.context(), "hess_merge_input", current_func);

    // The scheme-vector path reads the point through this slot so a (list …)
    // point can be normalized to a Scheme vector before it (mirrors gradient's
    // grad_list_to_svec). Without the normalization a HEAP_SUBTYPE_CONS point
    // fell through to the tensor path and its cons cell was misread as
    // [length][elems] → SIGSEGV.
    llvm::AllocaInst* hess_input_slot;
    {
        llvm::IRBuilder<> hb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        hess_input_slot = hb.CreateAlloca(ctx_.taggedValueType(), nullptr, "hess_input_pt");
    }
    ctx_.builder().CreateStore(vector_val, hess_input_slot);

    // First check for HEAP_PTR (consolidated format)
    ctx_.builder().CreateCondBr(hess_is_heap_ptr, hess_heap_dispatch, hess_check_legacy);

    // HEAP_PTR dispatch - read subtype from header
    ctx_.builder().SetInsertPoint(hess_heap_dispatch);
    Value* hess_heap_ptr_val = tagged_.unpackPtr(vector_val);
    Value* hess_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), hess_heap_ptr_val, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* hess_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), hess_header_ptr);
    Value* hess_is_vec_subtype = ctx_.builder().CreateICmpEQ(hess_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    ctx_.builder().CreateCondBr(hess_is_vec_subtype, hess_scheme_vector_input, hess_check_cons);

    // A (list …) point is a cons cell (HEAP_SUBTYPE_CONS): convert it to a Scheme
    // vector so it takes the same path as a (vector …) point, instead of being
    // misread as a tensor.
    ctx_.builder().SetInsertPoint(hess_check_cons);
    Value* hess_is_cons_subtype = ctx_.builder().CreateICmpEQ(hess_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    ctx_.builder().CreateCondBr(hess_is_cons_subtype, hess_list_to_svec, hess_tensor_input);

    ctx_.builder().SetInsertPoint(hess_list_to_svec);
    {
        Value* l2s_arena = ctx_.currentArena();
        llvm::Function* l2s_fn = ctx_.module().getFunction("eshkol_list_to_svec");
        if (!l2s_fn) {
            llvm::FunctionType* l2s_ty = llvm::FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            l2s_fn = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                "eshkol_list_to_svec", &ctx_.module());
        }
        Value* hess_svec = ctx_.builder().CreateCall(l2s_fn, {l2s_arena, hess_input_slot});
        Value* hess_svec_int = ctx_.builder().CreatePtrToInt(hess_svec, ctx_.int64Type());
        Value* hess_svec_tagged = tagged_.packPtr(hess_svec_int, ESHKOL_VALUE_HEAP_PTR);
        ctx_.builder().CreateStore(hess_svec_tagged, hess_input_slot);
        ctx_.builder().CreateBr(hess_scheme_vector_input);
    }

    // Legacy VECTOR_PTR fallback
    ctx_.builder().SetInsertPoint(hess_check_legacy);
    ctx_.builder().CreateCondBr(hess_is_legacy_vector, hess_scheme_vector_input, hess_tensor_input);

    // SCHEME VECTOR: Convert to tensor format
    ctx_.builder().SetInsertPoint(hess_scheme_vector_input);

    Value* hess_scheme_input_val = ctx_.builder().CreateLoad(ctx_.taggedValueType(), hess_input_slot);
    Value* hess_scheme_vec_ptr_int = tagged_.unpackInt64(hess_scheme_input_val);
    Value* hess_scheme_vec_ptr = ctx_.builder().CreateIntToPtr(hess_scheme_vec_ptr_int, ctx_.builder().getPtrTy());
    Value* hess_scheme_len_ptr = ctx_.builder().CreateBitCast(hess_scheme_vec_ptr, PointerType::getUnqual(ctx_.context()));
    Value* hess_scheme_len = ctx_.builder().CreateLoad(ctx_.int64Type(), hess_scheme_len_ptr);

    // Allocate tensor via arena (OALR compliant - no malloc)
    Value* hess_typed_scheme_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions
    Value* hess_scheme_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* hess_scheme_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, hess_scheme_dims_size});
    Value* hess_typed_scheme_dims = ctx_.builder().CreatePointerCast(hess_scheme_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(hess_scheme_len, hess_typed_scheme_dims);

    ctx_.builder().CreateStore(hess_typed_scheme_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), hess_typed_scheme_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), hess_typed_scheme_tensor, 1));
    ctx_.builder().CreateStore(hess_scheme_len, ctx_.builder().CreateStructGEP(ctx_.tensorType(), hess_typed_scheme_tensor, 3));

    // Allocate and copy elements
    Value* hess_scheme_elems_size = ctx_.builder().CreateMul(hess_scheme_len,
        ConstantInt::get(ctx_.int64Type(), sizeof(int64_t)));
    Value* hess_scheme_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, hess_scheme_elems_size});
    Value* hess_typed_scheme_elems = ctx_.builder().CreatePointerCast(hess_scheme_elems_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(hess_typed_scheme_elems, ctx_.builder().CreateStructGEP(ctx_.tensorType(), hess_typed_scheme_tensor, 2));

    // Copy elements loop
    Value* hess_scheme_elem_base = ctx_.builder().CreateGEP(ctx_.int8Type(), hess_scheme_vec_ptr,
        ConstantInt::get(ctx_.int64Type(), 8));
    Value* hess_scheme_elem_base_typed = ctx_.builder().CreateBitCast(hess_scheme_elem_base, PointerType::getUnqual(ctx_.context()));

    BasicBlock* hess_svec_copy_cond = BasicBlock::Create(ctx_.context(), "hess_svec_copy_cond", current_func);
    BasicBlock* hess_svec_copy_body = BasicBlock::Create(ctx_.context(), "hess_svec_copy_body", current_func);
    BasicBlock* hess_svec_copy_done = BasicBlock::Create(ctx_.context(), "hess_svec_copy_done", current_func);

    Value* hess_svec_copy_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "hess_svec_copy_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), hess_svec_copy_i);
    ctx_.builder().CreateBr(hess_svec_copy_cond);

    ctx_.builder().SetInsertPoint(hess_svec_copy_cond);
    Value* hess_svec_i = ctx_.builder().CreateLoad(ctx_.int64Type(), hess_svec_copy_i);
    Value* hess_svec_cond = ctx_.builder().CreateICmpULT(hess_svec_i, hess_scheme_len);
    ctx_.builder().CreateCondBr(hess_svec_cond, hess_svec_copy_body, hess_svec_copy_done);

    ctx_.builder().SetInsertPoint(hess_svec_copy_body);
    Value* hess_svec_src_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), hess_scheme_elem_base_typed, hess_svec_i);
    Value* hess_svec_tagged_elem = ctx_.builder().CreateLoad(ctx_.taggedValueType(), hess_svec_src_ptr);
    Value* hess_svec_double_val = adPointToDouble(hess_svec_tagged_elem, "hessian");   // ESH-0393
    Value* hess_svec_as_int64 = ctx_.builder().CreateBitCast(hess_svec_double_val, ctx_.int64Type());
    Value* hess_svec_dst_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), hess_typed_scheme_elems, hess_svec_i);
    ctx_.builder().CreateStore(hess_svec_as_int64, hess_svec_dst_ptr);
    Value* hess_svec_next_i = ctx_.builder().CreateAdd(hess_svec_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(hess_svec_next_i, hess_svec_copy_i);
    ctx_.builder().CreateBr(hess_svec_copy_cond);

    ctx_.builder().SetInsertPoint(hess_svec_copy_done);
    Value* hess_scheme_tensor_int = ctx_.builder().CreatePtrToInt(hess_typed_scheme_tensor, ctx_.int64Type());
    Value* hess_scheme_vector_tagged = tagged_.packPtr(hess_scheme_tensor_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(hess_merge_input);
    BasicBlock* hess_scheme_exit = ctx_.builder().GetInsertBlock();

    // TENSOR INPUT: Ensure it's a tagged value (scalar inputs may arrive as raw doubles)
    ctx_.builder().SetInsertPoint(hess_tensor_input);
    Value* hess_tensor_tagged = vector_val;
    if (hess_tensor_tagged->getType() != ctx_.taggedValueType()) {
        if (hess_tensor_tagged->getType()->isDoubleTy()) {
            hess_tensor_tagged = tagged_.packDouble(hess_tensor_tagged);
        } else if (hess_tensor_tagged->getType()->isIntegerTy(64)) {
            hess_tensor_tagged = tagged_.packInt64(hess_tensor_tagged, true);
        }
        // If still not tagged after these checks, the type is already ptr/struct
        // which will be handled downstream
    }
    ctx_.builder().CreateBr(hess_merge_input);
    BasicBlock* hess_tensor_exit = ctx_.builder().GetInsertBlock();

    // MERGE
    ctx_.builder().SetInsertPoint(hess_merge_input);
    PHINode* hess_actual_input = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "hess_input");
    hess_actual_input->addIncoming(hess_scheme_vector_tagged, hess_scheme_exit);
    hess_actual_input->addIncoming(hess_tensor_tagged, hess_tensor_exit);

    // Extract tensor pointer from merged input
    Value* vector_ptr_int = tagged_.unpackInt64(hess_actual_input);

    // Use class member ctx_.tensorType() (shared by all tensor operations)

    // Extract input dimension n
    Value* input_ptr = ctx_.builder().CreateIntToPtr(vector_ptr_int, ctx_.builder().getPtrTy());
    
    Value* input_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), input_ptr, 0);
    Value* input_dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), input_dims_field);
    Value* typed_input_dims = ctx_.builder().CreatePointerCast(input_dims_ptr, ctx_.builder().getPtrTy());
    
    Value* input_elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), input_ptr, 2);
    Value* input_elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), input_elements_field);
    Value* typed_input_elements = ctx_.builder().CreatePointerCast(input_elements_ptr, ctx_.builder().getPtrTy());
    
    Value* n_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_input_dims,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* n = ctx_.builder().CreateLoad(ctx_.int64Type(), n_ptr);

    // Allocate n×n Hessian matrix via arena (OALR compliant - no malloc)
    Value* typed_hess_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions [n, n]
    Value* hess_dims_size = ctx_.builder().CreateMul(
        ConstantInt::get(ctx_.int64Type(), 2),
        ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t)));
    Value* hess_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, hess_dims_size});
    Value* typed_hess_dims = ctx_.builder().CreatePointerCast(hess_dims_ptr, ctx_.builder().getPtrTy());

    ctx_.builder().CreateStore(n, typed_hess_dims);
    Value* hess_dim1_slot = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_hess_dims,
        ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(n, hess_dim1_slot);

    Value* hess_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_hess_ptr, 0);
    ctx_.builder().CreateStore(typed_hess_dims, hess_dims_field);

    Value* hess_num_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_hess_ptr, 1);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 2), hess_num_dims_field);

    Value* total_hess_elems = ctx_.builder().CreateMul(n, n);
    Value* hess_total_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_hess_ptr, 3);
    ctx_.builder().CreateStore(total_hess_elems, hess_total_field);

    // Allocate elements array
    Value* hess_elems_size = ctx_.builder().CreateMul(total_hess_elems,
        ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* hess_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, hess_elems_size});
    Value* typed_hess_elems = ctx_.builder().CreatePointerCast(hess_elems_ptr, ctx_.builder().getPtrTy());

    Value* hess_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_hess_ptr, 2);
    ctx_.builder().CreateStore(typed_hess_elems, hess_elems_field);

    // ── EXACT vector/tensor Hessian via forward-over-forward AD (ESH-0121) ──
    //
    // H[i][j] = ∂²f/∂xᵢ∂xⱼ. For each (i,j) build a Scheme vector whose element k
    // is the dual jet {x_k, e1 = (k==i), e2 = (k==j)} (both perturbation slots on
    // the same component when i==j), evaluate f ONCE, and read the mixed e1·e2
    // coefficient (field 3) of the returned jet. This is machine-precision and,
    // crucially, FINITE-DIFFERENCE-FREE: off-diagonals of separable functions are
    // EXACTLY 0, and the previous ε-perturbed reverse-gradient sweep (which also
    // silently returned zeros whenever f differentiated through an inner
    // forward-mode derivative) is gone. It generalizes the single-argument
    // makeDual4 field-3 trick already used by the scalar and multi-parameter
    // Hessian paths to a single VECTOR parameter whose components are duals.
    //
    // Forward-over-reverse composition (ESH-0121): when f differentiates THROUGH
    // an inner forward `derivative`/`gradient` (e.g. f(v) = (derivative g 2.0)
    // where g captures v), the two Hessian directions occupy e1/e2, so we
    // pre-raise the runtime perturbation level to 2 — seedForwardAndPush then
    // routes the inner forward pass to the INDEPENDENT ep jet dimension (kJetEp,
    // ESH-0117), leaving e1/e2 for the Hessian. The inner derivative extracts its
    // d/dep slice, whose field-3 mixed term is exactly ∂²(∂f/∂z)/∂xᵢ∂xⱼ. No slot
    // collision, exact at every (i,j).
    Value* hff_one_d  = ConstantFP::get(ctx_.doubleType(), 1.0);
    Value* hff_zero_d = ConstantFP::get(ctx_.doubleType(), 0.0);
    Value* hff_zero64 = ConstantInt::get(ctx_.int64Type(), 0);
    Value* hff_one64  = ConstantInt::get(ctx_.int64Type(), 1);

    // Hoist loop-counter allocas to the entry block so the nested sweep does not
    // grow the stack per iteration.
    llvm::AllocaInst* hff_j_idx;
    llvm::AllocaInst* hff_i_idx;
    llvm::AllocaInst* hff_k_idx;
    {
        llvm::IRBuilder<> eb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        hff_j_idx = eb.CreateAlloca(ctx_.int64Type(), nullptr, "hess_ff_j");
        hff_i_idx = eb.CreateAlloca(ctx_.int64Type(), nullptr, "hess_ff_i");
        hff_k_idx = eb.CreateAlloca(ctx_.int64Type(), nullptr, "hess_ff_k");
    }

    // Save + raise the forward perturbation level (restored after the sweep), and
    // null out the reverse tape so any inner derivative stays in pure forward mode
    // (eshkol_ad_mixed_record no-ops on a null tape). Both are restored afterward
    // to keep an enclosing gradient/jacobian pass intact.
    Value* hff_saved_level = adPertLevelLoad();
    adPertLevelStore(ConstantInt::get(ctx_.int64Type(), 2));
    Value* hff_saved_tape = ctx_.builder().CreateLoad(
        PointerType::getUnqual(ctx_.context()), ctx_.currentAdTape());
    ctx_.builder().CreateStore(
        ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())), ctx_.currentAdTape());

    // ── column loop: j ──
    BasicBlock* hff_j_cond = BasicBlock::Create(ctx_.context(), "hff_j_cond", current_func);
    BasicBlock* hff_j_body = BasicBlock::Create(ctx_.context(), "hff_j_body", current_func);
    BasicBlock* hff_j_exit = BasicBlock::Create(ctx_.context(), "hff_j_exit", current_func);
    ctx_.builder().CreateStore(hff_zero64, hff_j_idx);
    ctx_.builder().CreateBr(hff_j_cond);

    ctx_.builder().SetInsertPoint(hff_j_cond);
    Value* hff_j = ctx_.builder().CreateLoad(ctx_.int64Type(), hff_j_idx);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(hff_j, n), hff_j_body, hff_j_exit);

    ctx_.builder().SetInsertPoint(hff_j_body);

    // ── row loop: i ──
    BasicBlock* hff_i_cond = BasicBlock::Create(ctx_.context(), "hff_i_cond", current_func);
    BasicBlock* hff_i_body = BasicBlock::Create(ctx_.context(), "hff_i_body", current_func);
    BasicBlock* hff_i_exit = BasicBlock::Create(ctx_.context(), "hff_i_exit", current_func);
    ctx_.builder().CreateStore(hff_zero64, hff_i_idx);
    ctx_.builder().CreateBr(hff_i_cond);

    ctx_.builder().SetInsertPoint(hff_i_cond);
    Value* hff_i = ctx_.builder().CreateLoad(ctx_.int64Type(), hff_i_idx);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(hff_i, n), hff_i_body, hff_i_exit);

    ctx_.builder().SetInsertPoint(hff_i_body);

    // Build a Scheme vector of n dual jets (subtype VECTOR, so f's vector-ref
    // returns the tagged dual element and scalar arithmetic dispatches to the
    // forward-mode dual path).
    Value* hff_vec = ctx_.builder().CreateCall(mem_.getArenaAllocateVectorWithHeader(), {arena_ptr, n});
    ctx_.builder().CreateStore(n, hff_vec);   // length at offset 0
    Value* hff_vec_elems8 = ctx_.builder().CreateGEP(ctx_.int8Type(), hff_vec,
        ConstantInt::get(ctx_.int64Type(), 8));
    Value* hff_vec_elems = ctx_.builder().CreatePointerCast(hff_vec_elems8, ctx_.ptrType());

    // ── fill loop: k ──
    BasicBlock* hff_k_cond = BasicBlock::Create(ctx_.context(), "hff_k_cond", current_func);
    BasicBlock* hff_k_body = BasicBlock::Create(ctx_.context(), "hff_k_body", current_func);
    BasicBlock* hff_k_exit = BasicBlock::Create(ctx_.context(), "hff_k_exit", current_func);
    ctx_.builder().CreateStore(hff_zero64, hff_k_idx);
    ctx_.builder().CreateBr(hff_k_cond);

    ctx_.builder().SetInsertPoint(hff_k_cond);
    Value* hff_k = ctx_.builder().CreateLoad(ctx_.int64Type(), hff_k_idx);
    ctx_.builder().CreateCondBr(ctx_.builder().CreateICmpULT(hff_k, n), hff_k_body, hff_k_exit);

    ctx_.builder().SetInsertPoint(hff_k_body);
    Value* hff_xk_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_input_elements, hff_k);
    Value* hff_xk_i64 = ctx_.builder().CreateLoad(ctx_.int64Type(), hff_xk_ptr);
    Value* hff_xk = ctx_.builder().CreateBitCast(hff_xk_i64, ctx_.doubleType());
    Value* hff_d1 = ctx_.builder().CreateSelect(
        ctx_.builder().CreateICmpEQ(hff_k, hff_i), hff_one_d, hff_zero_d);
    Value* hff_d2 = ctx_.builder().CreateSelect(
        ctx_.builder().CreateICmpEQ(hff_k, hff_j), hff_one_d, hff_zero_d);
    Value* hff_dual = packDualToTagged(makeDual8(ctx_, hff_xk, hff_d1, hff_d2, hff_zero_d,
        hff_zero_d, hff_zero_d, hff_zero_d, hff_zero_d));
    Value* hff_dst = ctx_.builder().CreateGEP(ctx_.taggedValueType(), hff_vec_elems, hff_k);
    ctx_.builder().CreateStore(hff_dual, hff_dst);
    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(hff_k, hff_one64), hff_k_idx);
    ctx_.builder().CreateBr(hff_k_cond);

    ctx_.builder().SetInsertPoint(hff_k_exit);
    Value* hff_vec_int = ctx_.builder().CreatePtrToInt(hff_vec, ctx_.int64Type());
    Value* hff_vec_tagged = tagged_.packPtr(hff_vec_int, ESHKOL_VALUE_HEAP_PTR);

    // Evaluate f once on the seeded dual vector.
    Value* hff_out;
    if (func_ptr) {
        std::vector<Value*> hff_args = {hff_vec_tagged};
        std::vector<Value*> hff_caps = loadCapturesForAutodiff(func_ptr, "Hessian forward-over-forward", op->hessian_op.function);
        hff_args.insert(hff_args.end(), hff_caps.begin(), hff_caps.end());
        hff_out = ctx_.builder().CreateCall(func_ptr, hff_args);
    } else {
        hff_out = closure_call_callback_(hessian_closure_val, {hff_vec_tagged}, "hessian-ff", callback_context_);
    }

    // H[i][j] = mixed e1·e2 coefficient of f's returned jet (0 if f is not a dual,
    // e.g. a component-independent constant).
    Value* hff_rd = safeUnpackDualFromTagged(hff_out);
    Value* hff_hij = dualField(ctx_, hff_rd, 3);
    Value* hff_lin = ctx_.builder().CreateAdd(ctx_.builder().CreateMul(hff_i, n), hff_j);
    Value* hff_store_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_hess_elems, hff_lin);
    ctx_.builder().CreateStore(hff_hij, hff_store_ptr);

    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(hff_i, hff_one64), hff_i_idx);
    ctx_.builder().CreateBr(hff_i_cond);

    ctx_.builder().SetInsertPoint(hff_i_exit);
    ctx_.builder().CreateStore(ctx_.builder().CreateAdd(hff_j, hff_one64), hff_j_idx);
    ctx_.builder().CreateBr(hff_j_cond);

    ctx_.builder().SetInsertPoint(hff_j_exit);

    // Restore the enclosing perturbation level and reverse tape.
    adPertLevelStore(hff_saved_level);
    ctx_.builder().CreateStore(hff_saved_tape, ctx_.currentAdTape());
    
    eshkol_info("Hessian computation complete");
    // Tag as TENSOR_PTR for proper display handling
    Value* hess_result_int = ctx_.builder().CreatePtrToInt(typed_hess_ptr, ctx_.int64Type());
    Value* hess_vec_ret = tagged_.packPtr(hess_result_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateStore(hess_vec_ret, hn_slot);
    ctx_.builder().CreateBr(hn_done);
    ctx_.builder().SetInsertPoint(hn_done);
    hess_vec_ret = ctx_.builder().CreateLoad(ctx_.taggedValueType(), hn_slot);
    if (hess_rt_dispatch) {
        ctx_.builder().CreateStore(hess_vec_ret, hess_rt_slot);
        ctx_.builder().CreateBr(hess_rt_done);
        ctx_.builder().SetInsertPoint(hess_rt_done);
        return ctx_.builder().CreateLoad(ctx_.taggedValueType(), hess_rt_slot);
    }
    return hess_vec_ret;
}


/**
 * @brief Allocate an arena-backed 1-D tensor of the given runtime length, zero-filled.
 *
 * Emits an OALR-compliant (arena, no malloc) tensor with num_dimensions = 1,
 * total_elements = dimension, and a runtime loop that stores 0.0 into every element.
 *
 * @param dimension Runtime i64 giving the vector length.
 * @return The tensor structure pointer as an i64 (not tagged).
 */
llvm::Value* AutodiffCodegen::createNullVectorTensor(llvm::Value* dimension) {
    using namespace llvm;
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Get arena for OALR-compliant allocation
    Value* arena_ptr = ctx_.currentArena();

    // Allocate tensor structure via arena (OALR compliant - no malloc)
    Value* typed_tensor_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Allocate dimensions array (1D vector of given dimension)
    Value* dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, dims_size});
    Value* typed_dims_ptr = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(dimension, typed_dims_ptr);  // Runtime dimension!

    // Store tensor metadata
    ctx_.builder().CreateStore(typed_dims_ptr,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_tensor_ptr, 0));  // dimensions
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_tensor_ptr, 1));  // num_dimensions = 1
    ctx_.builder().CreateStore(dimension,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_tensor_ptr, 3));  // total_elements = dimension

    // Allocate elements array (dimension * sizeof(double))
    Value* elems_size = ctx_.builder().CreateMul(dimension,
        ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, elems_size});
    Value* typed_elems_ptr = ctx_.builder().CreatePointerCast(elems_ptr, ctx_.builder().getPtrTy());
    
    // Zero all elements using RUNTIME LOOP (n-dimensional!)
    BasicBlock* zero_cond = BasicBlock::Create(ctx_.context(), "null_vec_zero_cond", current_func);
    BasicBlock* zero_body = BasicBlock::Create(ctx_.context(), "null_vec_zero_body", current_func);
    BasicBlock* zero_exit = BasicBlock::Create(ctx_.context(), "null_vec_zero_exit", current_func);
    
    Value* idx_ptr = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "zero_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), idx_ptr);
    ctx_.builder().CreateBr(zero_cond);
    
    ctx_.builder().SetInsertPoint(zero_cond);
    Value* idx = ctx_.builder().CreateLoad(ctx_.int64Type(), idx_ptr);
    Value* idx_less = ctx_.builder().CreateICmpULT(idx, dimension);
    ctx_.builder().CreateCondBr(idx_less, zero_body, zero_exit);
    
    ctx_.builder().SetInsertPoint(zero_body);
    Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_elems_ptr, idx);
    ctx_.builder().CreateStore(ConstantFP::get(ctx_.doubleType(), 0.0), elem_ptr);
    Value* next_idx = ctx_.builder().CreateAdd(idx, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_idx, idx_ptr);
    ctx_.builder().CreateBr(zero_cond);
    
    ctx_.builder().SetInsertPoint(zero_exit);
    
    ctx_.builder().CreateStore(typed_elems_ptr,
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_tensor_ptr, 2));  // elements
    
    // Return tensor pointer as i64
    return ctx_.builder().CreatePtrToInt(typed_tensor_ptr, ctx_.int64Type());
}


/**
 * @brief Extract a single scalar element from an N-dimensional tensor by index vector.
 *
 * Reads the tensor's dimension array to compute a row-major linear index
 * (idx[0] times stride0 plus ... plus idx[n-1]), loads the element as an int64
 * bit pattern, and bit-casts it to a double. For 2-D tensors (Jacobian, Hessian)
 * pass indices = [row, col].
 *
 * @param tensor_ptr Pointer to the tensor structure.
 * @param indices One index per tensor dimension.
 * @return The addressed element as a double value.
 */
llvm::Value* AutodiffCodegen::extractTensorElement(llvm::Value* tensor_ptr, std::vector<llvm::Value*> indices) {
    using namespace llvm;
    // Get tensor dimensions
    Value* dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), tensor_ptr, 0);
    Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field);
    Value* typed_dims = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());


    // Get elements array
    Value* elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), tensor_ptr, 2);
    Value* elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), elements_field);
    Value* typed_elements = ctx_.builder().CreatePointerCast(elements_ptr, ctx_.builder().getPtrTy());

    // Compute linear index using row-major ordering
    // linear_idx = idx[0] * (dims[1] * dims[2] * ...) + idx[1] * (dims[2] * ...) + ... + idx[n-1]
    Value* linear_idx = ConstantInt::get(ctx_.int64Type(), 0);

    for (size_t i = 0; i < indices.size(); i++) {
        // Compute stride for dimension i (product of all subsequent dimensions)
        Value* stride = ConstantInt::get(ctx_.int64Type(), 1);
        for (size_t j = i + 1; j < indices.size(); j++) {
            Value* dim_j_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_dims,
                ConstantInt::get(ctx_.int64Type(), j));
            Value* dim_j = ctx_.builder().CreateLoad(ctx_.int64Type(), dim_j_ptr);
            stride = ctx_.builder().CreateMul(stride, dim_j);
        }
        // Add idx[i] * stride to linear index
        Value* contribution = ctx_.builder().CreateMul(indices[i], stride);
        linear_idx = ctx_.builder().CreateAdd(linear_idx, contribution);
    }

    // Load element as int64 (bit pattern of double)
    Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_elements, linear_idx);
    Value* elem_bits = ctx_.builder().CreateLoad(ctx_.int64Type(), elem_ptr);

    // Convert int64 bit pattern back to double
    Value* elem_double = ctx_.builder().CreateBitCast(elem_bits, ctx_.doubleType());

    return elem_double;
}

/**
 * @brief Convenience wrapper: extract element [row, col] from a 2-D tensor (Jacobian/Hessian).
 *
 * Delegates to extractTensorElement with the two indices.
 *
 * @param jacobian_ptr Pointer to the 2-D tensor structure.
 * @param row_idx Row index.
 * @param col_idx Column index.
 * @param n Matrix dimension (unused; kept for call-site clarity).
 * @return The addressed element as a double value.
 */
llvm::Value* AutodiffCodegen::extractJacobianElement(llvm::Value* jacobian_ptr, llvm::Value* row_idx, llvm::Value* col_idx, llvm::Value* n) {
    using namespace llvm;
    // Use the general N-dimensional extractor with 2 indices
    return extractTensorElement(jacobian_ptr, {row_idx, col_idx});
}


/**
 * @brief Emit IR that computes the divergence of a vector field F: R^n -> R^n.
 *
 * The divergence is the trace of the Jacobian, so this builds the Jacobian via
 * jacobian(), validates it is a tensor type, then sums the diagonal entries
 * J[0,0] + J[1,1] + ... + J[n-1,n-1]. Invalid Jacobian types yield 0.0.
 *
 * @param op ESHKOL_DIVERGENCE_OP with divergence_op.function and divergence_op.point.
 * @return Tagged double holding the scalar divergence, or nullptr on error.
 */

/**
 * @brief ADR-0027: when the sub-result of a composed vector operator (the
 *        Jacobian of divergence/curl, the Hessian of laplacian, the gradient of
 *        directional-derivative) holds carriers of enclosing passes, finish the
 *        operator in the runtime's generic arithmetic instead of reading raw
 *        doubles. Emits the fork; on return the builder is in the ordinary
 *        continuation, and `gen_value`/`gen_exit` name the carrier arm's result.
 */
void AutodiffCodegen::emitCarrierCombinatorFork(llvm::Value* sub_tagged, llvm::Value* extra_tagged,
                                                const char* runtime_fn,
                                                llvm::Value*& gen_value, llvm::BasicBlock*& gen_exit) {
    using namespace llvm;
    auto& b = ctx_.builder();
    Function* fn = b.GetInsertBlock()->getParent();
    AllocaInst *sub, *extra = nullptr, *out;
    {
        IRBuilder<> eb(&fn->getEntryBlock(), fn->getEntryBlock().begin());
        sub = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "carrier_sub");
        if (extra_tagged) extra = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "carrier_extra");
        out = eb.CreateAlloca(ctx_.taggedValueType(), nullptr, "carrier_out");
    }
    b.CreateStore(sub_tagged, sub);
    Value* has = b.CreateICmpNE(b.CreateCall(ctx_.module().getOrInsertFunction("eshkol_ad_point_has_carrier",
        FunctionType::get(ctx_.int32Type(), {ctx_.ptrType()}, false)), {sub}),
        ConstantInt::get(ctx_.int32Type(), 0));
    BasicBlock* gen_bb = BasicBlock::Create(ctx_.context(), "carrier_combinator", fn);
    BasicBlock* cont_bb = BasicBlock::Create(ctx_.context(), "carrier_plain", fn);
    b.CreateCondBr(has, gen_bb, cont_bb);
    b.SetInsertPoint(gen_bb);
    if (extra) {
        b.CreateStore(extra_tagged, extra);
        b.CreateCall(ctx_.module().getOrInsertFunction(runtime_fn,
            FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
            {getArenaPtr(), sub, extra, out});
    } else {
        b.CreateCall(ctx_.module().getOrInsertFunction(runtime_fn,
            FunctionType::get(ctx_.voidType(), {ctx_.ptrType(), ctx_.ptrType(), ctx_.ptrType()}, false)),
            {getArenaPtr(), sub, out});
    }
    gen_value = b.CreateLoad(ctx_.taggedValueType(), out, "carrier_result");
    gen_exit = b.GetInsertBlock();
    b.SetInsertPoint(cont_bb);
}

llvm::Value* AutodiffCodegen::divergence(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;
    if (!op->divergence_op.function || !op->divergence_op.point) {
        eshkol_error("Invalid divergence operation - missing function or point");
        return nullptr;
    }
    
    eshkol_info("Computing divergence of vector field");
    
    // The divergence is the sum of diagonal elements of the Jacobian
    // For F: ℝⁿ → ℝⁿ, Jacobian is n×n, divergence is trace(J)
    
    // Compute Jacobian matrix first
    eshkol_operations_t jacobian_temp;
    jacobian_temp.op = ESHKOL_JACOBIAN_OP;
    jacobian_temp.jacobian_op.function = op->divergence_op.function;
    jacobian_temp.jacobian_op.point = op->divergence_op.point;
    
    Value* jacobian_tagged = jacobian(&jacobian_temp);
    if (!jacobian_tagged) {
        eshkol_error("Failed to compute Jacobian for divergence");
        return nullptr;
    }
    Value* div_gen = nullptr;
    BasicBlock* div_gen_exit = nullptr;
    emitCarrierCombinatorFork(jacobian_tagged, nullptr, "eshkol_ad_generic_trace", div_gen, div_gen_exit);
    
    // ENHANCED TYPE CHECK: Verify Jacobian is a valid tensor (same fix as Jacobian operator)
    Value* jacobian_type = tagged_.getType(jacobian_tagged);
    Value* jacobian_base_type = tagged_.getBaseType(jacobian_type);

    Value* jac_is_tensor_ptr = ctx_.builder().CreateICmpEQ(jacobian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* jac_is_ad_tensor = ctx_.builder().CreateICmpEQ(jacobian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    Value* jac_is_valid = ctx_.builder().CreateOr(jac_is_tensor_ptr, jac_is_ad_tensor);
    
    Function* div_current_func = ctx_.builder().GetInsertBlock()->getParent();
    BasicBlock* jacobian_valid = BasicBlock::Create(ctx_.context(), "div_jac_valid", div_current_func);
    BasicBlock* jacobian_invalid = BasicBlock::Create(ctx_.context(), "div_jac_invalid", div_current_func);
    BasicBlock* div_final = BasicBlock::Create(ctx_.context(), "div_final", div_current_func);
    
    ctx_.builder().CreateCondBr(jac_is_valid, jacobian_valid, jacobian_invalid);
    
    // Invalid jacobian: return 0.0 instead of crashing (only for genuinely invalid types)
    ctx_.builder().SetInsertPoint(jacobian_invalid);
    eshkol_debug("Divergence: Jacobian returned non-tensor type, returning 0.0");
    Value* zero_result = ConstantFP::get(ctx_.doubleType(), 0.0);
    ctx_.builder().CreateBr(div_final);
    
    // Valid jacobian: continue with normal computation
    ctx_.builder().SetInsertPoint(jacobian_valid);
    
    // Extract tensor pointer from validated tagged value
    Value* jacobian_ptr_int = tagged_.unpackInt64(jacobian_tagged);
    Value* jacobian_ptr = ctx_.builder().CreateIntToPtr(jacobian_ptr_int, ctx_.builder().getPtrTy());
    
    // Extract dimension n from Jacobian (it's n×n)
    Value* dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), jacobian_ptr, 0);
    Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field);
    Value* typed_dims_ptr = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());
    
    Value* n_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_dims_ptr,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* n = ctx_.builder().CreateLoad(ctx_.int64Type(), n_ptr);
    
    // Sum diagonal elements: J[0,0] + J[1,1] + ... + J[n-1,n-1]
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    BasicBlock* sum_loop_cond = BasicBlock::Create(ctx_.context(), "div_sum_cond", current_func);
    BasicBlock* sum_loop_body = BasicBlock::Create(ctx_.context(), "div_sum_body", current_func);
    BasicBlock* sum_loop_exit = BasicBlock::Create(ctx_.context(), "div_sum_exit", current_func);
    
    Value* sum_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "sum_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), sum_idx);
    
    Value* divergence_acc = ctx_.builder().CreateAlloca(ctx_.doubleType(), nullptr, "div_acc");
    ctx_.builder().CreateStore(ConstantFP::get(ctx_.doubleType(), 0.0), divergence_acc);
    
    ctx_.builder().CreateBr(sum_loop_cond);
    
    ctx_.builder().SetInsertPoint(sum_loop_cond);
    Value* i = ctx_.builder().CreateLoad(ctx_.int64Type(), sum_idx);
    Value* i_less_n = ctx_.builder().CreateICmpULT(i, n);
    ctx_.builder().CreateCondBr(i_less_n, sum_loop_body, sum_loop_exit);
    
    ctx_.builder().SetInsertPoint(sum_loop_body);
    
    // Extract J[i,i] from nested list structure (not direct double access!)
    Value* diagonal_elem = extractJacobianElement(jacobian_ptr, i, i, n);
    
    // Add to accumulator
    Value* current_div = ctx_.builder().CreateLoad(ctx_.doubleType(), divergence_acc);
    Value* new_div = ctx_.builder().CreateFAdd(current_div, diagonal_elem);
    ctx_.builder().CreateStore(new_div, divergence_acc);
    
    Value* next_i = ctx_.builder().CreateAdd(i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_i, sum_idx);
    ctx_.builder().CreateBr(sum_loop_cond);
    
    ctx_.builder().SetInsertPoint(sum_loop_exit);
    Value* divergence_result = ctx_.builder().CreateLoad(ctx_.doubleType(), divergence_acc);
    ctx_.builder().CreateBr(div_final);
    
    // Merge valid and invalid paths
    ctx_.builder().SetInsertPoint(div_final);
    PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.doubleType(), 2, "div_result");
    result_phi->addIncoming(zero_result, jacobian_invalid);
    result_phi->addIncoming(divergence_result, sum_loop_exit);

    eshkol_info("Divergence computation complete");
    Value* div_plain = tagged_.packDouble(result_phi);
    BasicBlock* div_plain_exit = ctx_.builder().GetInsertBlock();
    BasicBlock* div_join = BasicBlock::Create(ctx_.context(), "div_join", div_current_func);
    ctx_.builder().CreateBr(div_join);
    ctx_.builder().SetInsertPoint(div_gen_exit);
    ctx_.builder().CreateBr(div_join);
    ctx_.builder().SetInsertPoint(div_join);
    PHINode* div_all = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "div_all");
    div_all->addIncoming(div_plain, div_plain_exit);
    div_all->addIncoming(div_gen, div_gen_exit);
    return div_all;
}


/**
 * @brief Emit IR that computes the curl of a 3-D vector field (curl = nabla x F).
 *
 * Evaluates the input point (accepting Scheme vector or tensor forms), extracts
 * the dimension n, and requires n >= 2 (classic curl is 3-D; for n != 3 this
 * yields the generalized exterior-derivative 2-form). It builds the Jacobian and
 * combines its off-diagonal partials into the curl vector, e.g. in 3-D
 * (dFz/dy - dFy/dz, dFx/dz - dFz/dx, dFy/dx - dFx/dy). Dimensions below 2 or an
 * invalid Jacobian return a null vector.
 *
 * @param op ESHKOL_CURL_OP with curl_op.function and curl_op.point.
 * @return Tagged tensor pointer (HEAP_PTR) holding the curl vector, or nullptr on error.
 */
llvm::Value* AutodiffCodegen::curl(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;
    if (!op->curl_op.function || !op->curl_op.point) {
        eshkol_error("Invalid curl operation - missing function or point");
        return nullptr;
    }
    
    eshkol_info("Computing curl of 3D vector field");
    
    // First, validate that input is 3D
    Value* vector_val_raw = codegen_ast_callback_(op->curl_op.point, callback_context_);
    if (!vector_val_raw) {
        eshkol_error("Failed to evaluate curl point");
        return nullptr;
    }

    // Tensor literal fix: codegenTensor returns ptr-as-int64; wrap as HEAP_PTR
    Value* vector_val;
    if (vector_val_raw->getType() == ctx_.taggedValueType()) {
        vector_val = vector_val_raw;
    } else if (vector_val_raw->getType()->isIntegerTy(64) &&
               op->curl_op.point->type == ESHKOL_TENSOR) {
        vector_val = tagged_.packPtr(vector_val_raw, ESHKOL_VALUE_HEAP_PTR);
    } else if (vector_val_raw->getType()->isIntegerTy(64)) {
        vector_val = tagged_.packInt64(vector_val_raw, true);
    } else if (vector_val_raw->getType()->isDoubleTy()) {
        vector_val = tagged_.packDouble(vector_val_raw);
    } else {
        // Ensure tagged value (direct packing)
        vector_val = tagged_.packInt64(vector_val_raw, true);
    }

    // Get arena for OALR-compliant tensor allocation
    Value* arena_ptr = ctx_.currentArena();

    // M1 CONSOLIDATION: Handle HEAP_PTR (with subtype dispatch), legacy VECTOR_PTR, and tensor
    Value* curl_input_type = tagged_.getType(vector_val);
    Value* curl_input_base_type = tagged_.getBaseType(curl_input_type);
    Value* curl_is_heap_ptr = ctx_.builder().CreateICmpEQ(curl_input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* curl_is_legacy_vec = ctx_.builder().CreateICmpEQ(curl_input_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    BasicBlock* curl_heap_dispatch = BasicBlock::Create(ctx_.context(), "curl_heap_dispatch", current_func);
    BasicBlock* curl_check_legacy = BasicBlock::Create(ctx_.context(), "curl_check_legacy", current_func);
    BasicBlock* curl_check_cons = BasicBlock::Create(ctx_.context(), "curl_check_cons", current_func);
    BasicBlock* curl_list_to_svec = BasicBlock::Create(ctx_.context(), "curl_list_to_svec", current_func);
    BasicBlock* curl_scheme_input = BasicBlock::Create(ctx_.context(), "curl_scheme_input", current_func);
    BasicBlock* curl_tensor_input = BasicBlock::Create(ctx_.context(), "curl_tensor_input", current_func);
    BasicBlock* curl_merge_n = BasicBlock::Create(ctx_.context(), "curl_merge_n", current_func);

    // ESH-0360: normalize a (list …) point to a Scheme vector before the
    // length/dimension read below, mirroring jacobian's jac_list_to_svec. curl
    // also delegates to jacobian() (fixed there) for the derivative values, but
    // its OWN dimension extraction here would SIGSEGV on a HEAP_SUBTYPE_CONS
    // point misread as a tensor (found by the P8 escape-closure pillar).
    llvm::AllocaInst* curl_input_slot;
    {
        llvm::IRBuilder<> cb(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
        curl_input_slot = cb.CreateAlloca(ctx_.taggedValueType(), nullptr, "curl_input_pt");
    }
    ctx_.builder().CreateStore(vector_val, curl_input_slot);

    ctx_.builder().CreateCondBr(curl_is_heap_ptr, curl_heap_dispatch, curl_check_legacy);

    // HEAP_PTR dispatch - read subtype from header
    ctx_.builder().SetInsertPoint(curl_heap_dispatch);
    Value* curl_heap_ptr_val = tagged_.unpackPtr(vector_val);
    Value* curl_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), curl_heap_ptr_val, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* curl_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), curl_header_ptr);
    Value* curl_is_vec_subtype = ctx_.builder().CreateICmpEQ(curl_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    ctx_.builder().CreateCondBr(curl_is_vec_subtype, curl_scheme_input, curl_check_cons);

    // A (list …) point is a cons cell (HEAP_SUBTYPE_CONS): convert to a Scheme
    // vector so the length read below sees a vector, not a misread tensor.
    ctx_.builder().SetInsertPoint(curl_check_cons);
    Value* curl_is_cons_subtype = ctx_.builder().CreateICmpEQ(curl_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    ctx_.builder().CreateCondBr(curl_is_cons_subtype, curl_list_to_svec, curl_tensor_input);

    ctx_.builder().SetInsertPoint(curl_list_to_svec);
    {
        llvm::Function* l2s_fn = ctx_.module().getFunction("eshkol_list_to_svec");
        if (!l2s_fn) {
            llvm::FunctionType* l2s_ty = llvm::FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            l2s_fn = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                "eshkol_list_to_svec", &ctx_.module());
        }
        Value* curl_svec = ctx_.builder().CreateCall(l2s_fn, {arena_ptr, curl_input_slot});
        Value* curl_svec_int = ctx_.builder().CreatePtrToInt(curl_svec, ctx_.int64Type());
        ctx_.builder().CreateStore(tagged_.packPtr(curl_svec_int, ESHKOL_VALUE_HEAP_PTR), curl_input_slot);
        ctx_.builder().CreateBr(curl_scheme_input);
    }

    // Legacy VECTOR_PTR fallback
    ctx_.builder().SetInsertPoint(curl_check_legacy);
    ctx_.builder().CreateCondBr(curl_is_legacy_vec, curl_scheme_input, curl_tensor_input);

    // SCHEME VECTOR: Extract dimension from vector length
    ctx_.builder().SetInsertPoint(curl_scheme_input);
    Value* curl_effective_pt = ctx_.builder().CreateLoad(ctx_.taggedValueType(), curl_input_slot);
    Value* curl_svec_ptr_int = tagged_.unpackInt64(curl_effective_pt);
    Value* curl_svec_ptr = ctx_.builder().CreateIntToPtr(curl_svec_ptr_int, ctx_.builder().getPtrTy());
    Value* curl_svec_len_ptr = ctx_.builder().CreateBitCast(curl_svec_ptr, PointerType::getUnqual(ctx_.context()));
    Value* curl_svec_n = ctx_.builder().CreateLoad(ctx_.int64Type(), curl_svec_len_ptr);
    ctx_.builder().CreateBr(curl_merge_n);
    BasicBlock* curl_scheme_exit = ctx_.builder().GetInsertBlock();

    // TENSOR: Extract dimension from tensor structure
    ctx_.builder().SetInsertPoint(curl_tensor_input);
    Value* curl_tensor_ptr_int = tagged_.unpackInt64(vector_val);
    Value* curl_tensor_ptr = ctx_.builder().CreateIntToPtr(curl_tensor_ptr_int, ctx_.builder().getPtrTy());
    Value* dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), curl_tensor_ptr, 0);
    Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field);
    Value* typed_dims_ptr = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());
    Value* n_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_dims_ptr,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* curl_tensor_n = ctx_.builder().CreateLoad(ctx_.int64Type(), n_ptr);
    ctx_.builder().CreateBr(curl_merge_n);
    BasicBlock* curl_tensor_exit = ctx_.builder().GetInsertBlock();

    // MERGE: Get n from whichever path
    ctx_.builder().SetInsertPoint(curl_merge_n);
    PHINode* n = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "curl_n");
    n->addIncoming(curl_svec_n, curl_scheme_exit);
    n->addIncoming(curl_tensor_n, curl_tensor_exit);

    // ENHANCED VALIDATION: Accept n>=2 for general differential 2-forms
    // Classic curl is 3D, but generalized exterior derivative works in any dimension >= 2
    Value* n_ge_2 = ctx_.builder().CreateICmpUGE(n, ConstantInt::get(ctx_.int64Type(), 2));

    BasicBlock* dim_valid = BasicBlock::Create(ctx_.context(), "curl_dim_valid", current_func);
    BasicBlock* dim_invalid = BasicBlock::Create(ctx_.context(), "curl_dim_invalid", current_func);
    BasicBlock* curl_done = BasicBlock::Create(ctx_.context(), "curl_done", current_func);
    
    ctx_.builder().CreateCondBr(n_ge_2, dim_valid, dim_invalid);
    
    // Invalid dimension: return null vector for dim < 2
    ctx_.builder().SetInsertPoint(dim_invalid);
    eshkol_debug("Curl: dimension < 2, differential forms require at least 2D");
    Value* null_result_int = createNullVectorTensor(n);  // Use actual dimension, not hardcoded 3
    Value* null_result = tagged_.packPtr(null_result_int, ESHKOL_VALUE_HEAP_PTR);
    BasicBlock* dim_invalid_exit = ctx_.builder().GetInsertBlock();
    ctx_.builder().CreateBr(curl_done);
    
    // Valid dimension: compute curl (differential 2-form)
    // NOTE: For n!=3, this computes the generalized exterior derivative
    ctx_.builder().SetInsertPoint(dim_valid);
    
    // Compute Jacobian matrix (3×3)
    eshkol_operations_t jacobian_temp;
    jacobian_temp.op = ESHKOL_JACOBIAN_OP;
    jacobian_temp.jacobian_op.function = op->curl_op.function;
    jacobian_temp.jacobian_op.point = op->curl_op.point;
    
    Value* jacobian_tagged = jacobian(&jacobian_temp);
    if (!jacobian_tagged) {
        eshkol_error("Failed to compute Jacobian for curl");
        return nullptr;
    }
    Value* curl_gen = nullptr;
    BasicBlock* curl_gen_exit = nullptr;
    emitCarrierCombinatorFork(jacobian_tagged, nullptr, "eshkol_ad_generic_curl", curl_gen, curl_gen_exit);
    BasicBlock* curl_plain_bb = ctx_.builder().GetInsertBlock();
    ctx_.builder().SetInsertPoint(curl_gen_exit);
    ctx_.builder().CreateBr(curl_done);
    ctx_.builder().SetInsertPoint(curl_plain_bb);
    
    // ENHANCED TYPE CHECK: Verify Jacobian is a valid tensor (same fix as Jacobian operator)
    Value* jacobian_type = tagged_.getType(jacobian_tagged);
    Value* jacobian_base_type = tagged_.getBaseType(jacobian_type);

    Value* jac_is_tensor_ptr = ctx_.builder().CreateICmpEQ(jacobian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* jac_is_ad_tensor = ctx_.builder().CreateICmpEQ(jacobian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    Value* jac_is_valid = ctx_.builder().CreateOr(jac_is_tensor_ptr, jac_is_ad_tensor);
    
    BasicBlock* jac_valid = BasicBlock::Create(ctx_.context(), "curl_jac_valid", current_func);
    BasicBlock* jac_invalid = BasicBlock::Create(ctx_.context(), "curl_jac_invalid", current_func);
    
    // If IS valid tensor type, proceed; if NOT, error path
    ctx_.builder().CreateCondBr(jac_is_valid, jac_valid, jac_invalid);
    
    // Invalid jacobian: return null 3D vector (only for genuinely invalid types)
    ctx_.builder().SetInsertPoint(jac_invalid);
    eshkol_debug("Curl: Jacobian returned non-tensor type, returning null vector");
    Value* null_curl_int = createNullVectorTensor(
        ConstantInt::get(ctx_.int64Type(), 3)
    );
    // Tag as TENSOR_PTR for proper display
    Value* null_curl = tagged_.packPtr(null_curl_int, ESHKOL_VALUE_HEAP_PTR);
    BasicBlock* jac_invalid_exit = ctx_.builder().GetInsertBlock(); // Capture actual exit block!
    ctx_.builder().CreateBr(curl_done);
    
    // Valid jacobian: continue with normal computation
    ctx_.builder().SetInsertPoint(jac_valid);
    
    // Extract tensor pointer from validated tagged value
    Value* jacobian_ptr_int = tagged_.unpackInt64(jacobian_tagged);
    Value* jacobian_ptr = ctx_.builder().CreateIntToPtr(jacobian_ptr_int, ctx_.builder().getPtrTy());
    Value* n_const = ConstantInt::get(ctx_.int64Type(), 3);

    // LE-12 (second defect in this operator): the six extractions below name
    // row/column 2 unconditionally, but the dimension check above admits n >= 2
    // and the docs advertise the same ("Generalization: Works for n>=2
    // (differential 2-forms)", docs/API_REFERENCE.md). On a 2-D field the
    // Jacobian is 2x2, so J[2,1] and J[2,0] read one full row past the elements
    // array — an out-of-bounds load whose value is whatever the arena happens to
    // hold next, i.e. a wrong answer rather than a crash. Read the Jacobian's
    // OWN dims and substitute an exact 0.0 for any index outside them, which is
    // also the mathematically right value: a 2-D field embedded in 3-space has
    // F3 == 0 and no z-dependence, so every partial naming index 2 vanishes and
    // the curl reduces to (0, 0, dF2/dx - dF1/dy).
    Value* curl_jac_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), jacobian_ptr, 0);
    Value* curl_jac_dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), curl_jac_dims_field);
    Value* curl_jac_dims = ctx_.builder().CreatePointerCast(curl_jac_dims_ptr, ctx_.builder().getPtrTy());
    Value* curl_jac_m = ctx_.builder().CreateLoad(ctx_.int64Type(),
        ctx_.builder().CreateGEP(ctx_.int64Type(), curl_jac_dims, ConstantInt::get(ctx_.int64Type(), 0)));
    Value* curl_jac_n = ctx_.builder().CreateLoad(ctx_.int64Type(),
        ctx_.builder().CreateGEP(ctx_.int64Type(), curl_jac_dims, ConstantInt::get(ctx_.int64Type(), 1)));

    // Clamp the indices so the LOAD itself is always in bounds, then select the
    // real element or 0.0 on the result. Clamping (rather than branching) keeps
    // this straight-line, and the select discards the clamped read.
    auto curlPartial = [&](uint64_t row, uint64_t col) -> Value* {
        Value* r = ConstantInt::get(ctx_.int64Type(), row);
        Value* c = ConstantInt::get(ctx_.int64Type(), col);
        Value* in_range = ctx_.builder().CreateAnd(
            ctx_.builder().CreateICmpULT(r, curl_jac_m),
            ctx_.builder().CreateICmpULT(c, curl_jac_n));
        Value* zero_idx = ConstantInt::get(ctx_.int64Type(), 0);
        Value* safe_r = ctx_.builder().CreateSelect(in_range, r, zero_idx);
        Value* safe_c = ctx_.builder().CreateSelect(in_range, c, zero_idx);
        Value* elem = extractJacobianElement(jacobian_ptr, safe_r, safe_c, n_const);
        return ctx_.builder().CreateSelect(in_range, elem,
            ConstantFP::get(ctx_.doubleType(), 0.0));
    };
    
    // Extract specific partial derivatives from Jacobian's nested list structure
    // J[i,j] = ∂Fᵢ/∂xⱼ (row i, column j)
    // Jacobian elements are LIST POINTERS (rows), not doubles!
    
    // curl_x = ∂F₃/∂y - ∂F₂/∂z = J[2,1] - J[1,2]
    Value* dF3_dx2 = curlPartial(2, 1);
    Value* dF2_dx3 = curlPartial(1, 2);
    Value* curl_x = ctx_.builder().CreateFSub(dF3_dx2, dF2_dx3);

    // curl_y = ∂F₁/∂z - ∂F₃/∂x = J[0,2] - J[2,0]
    Value* dF1_dx3 = curlPartial(0, 2);
    Value* dF3_dx1 = curlPartial(2, 0);
    Value* curl_y = ctx_.builder().CreateFSub(dF1_dx3, dF3_dx1);

    // curl_z = ∂F₂/∂x - ∂F₁/∂y = J[1,0] - J[0,1]
    Value* dF2_dx1 = curlPartial(1, 0);
    Value* dF1_dx2 = curlPartial(0, 1);
    Value* curl_z = ctx_.builder().CreateFSub(dF2_dx1, dF1_dx2);
    
    // Create result 3D vector
    // Allocate result tensor via arena (OALR compliant - no malloc)
    Value* typed_result_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions [3]
    Value* result_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* result_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, result_dims_size});
    Value* typed_result_dims = ctx_.builder().CreatePointerCast(result_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 3), typed_result_dims);

    Value* result_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_ptr, 0);
    ctx_.builder().CreateStore(typed_result_dims, result_dims_field);

    Value* result_num_dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_ptr, 1);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1), result_num_dims_field);

    Value* result_total_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_ptr, 3);
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 3), result_total_field);

    // Allocate and fill elements [curl_x, curl_y, curl_z]
    Value* result_elems_size = ConstantInt::get(ctx_.int64Type(), 3 * sizeof(double));
    Value* result_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, result_elems_size});
    Value* typed_result_elems = ctx_.builder().CreatePointerCast(result_elems_ptr, ctx_.builder().getPtrTy());
    
    Value* result_elems_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), typed_result_ptr, 2);
    ctx_.builder().CreateStore(typed_result_elems, result_elems_field);
    
    // Store curl components
    Value* elem0_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_result_elems,
        ConstantInt::get(ctx_.int64Type(), 0));
    ctx_.builder().CreateStore(curl_x, elem0_ptr);
    
    Value* elem1_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_result_elems,
        ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(curl_y, elem1_ptr);
    
    Value* elem2_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), typed_result_elems,
        ConstantInt::get(ctx_.int64Type(), 2));
    ctx_.builder().CreateStore(curl_z, elem2_ptr);
    
    eshkol_info("Curl computation complete, returning 3D vector");
    Value* curl_result_int = ctx_.builder().CreatePtrToInt(typed_result_ptr, ctx_.int64Type());
    // Tag as TENSOR_PTR for proper display and type consistency
    Value* curl_result = tagged_.packPtr(curl_result_int, ESHKOL_VALUE_HEAP_PTR);
    ctx_.builder().CreateBr(curl_done);
    BasicBlock* dim_valid_exit = ctx_.builder().GetInsertBlock(); // Capture actual predecessor!
    
    // Merge all paths with tagged_value results (type-consistent!)
    ctx_.builder().SetInsertPoint(curl_done);
    PHINode* result_phi = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 4, "curl_result");
    result_phi->addIncoming(null_result, dim_invalid_exit);   // Already tagged
    result_phi->addIncoming(null_curl, jac_invalid_exit);     // Already tagged
    result_phi->addIncoming(curl_result, dim_valid_exit);
    result_phi->addIncoming(curl_gen, curl_gen_exit);
    
    return result_phi;
}


/**
 * @brief Emit IR that computes the Laplacian of a scalar field f: R^n -> R.
 *
 * The Laplacian is the trace of the Hessian, so this builds the Hessian via
 * hessian() and sums its diagonal second derivatives
 * H[0,0] + H[1,1] + ... + H[n-1,n-1]. For a 1-D (scalar-input) field the Hessian
 * comes back as a plain double f''(x), which is used directly; genuinely
 * non-numeric results fall back to 0.0.
 *
 * @param op ESHKOL_LAPLACIAN_OP with laplacian_op.function and laplacian_op.point.
 * @return Tagged double holding the scalar Laplacian, or nullptr on error.
 */
llvm::Value* AutodiffCodegen::laplacian(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;
    if (!op->laplacian_op.function || !op->laplacian_op.point) {
        eshkol_error("Invalid laplacian operation - missing function or point");
        return nullptr;
    }
    
    eshkol_info("Computing Laplacian of scalar field");
    
    // The Laplacian is the sum of diagonal elements of the Hessian
    // For f: ℝⁿ → ℝ, Hessian is n×n, Laplacian is trace(H)
    
    // Compute Hessian matrix first
    eshkol_operations_t hessian_temp;
    hessian_temp.op = ESHKOL_HESSIAN_OP;
    hessian_temp.hessian_op.function = op->laplacian_op.function;
    hessian_temp.hessian_op.point = op->laplacian_op.point;
    
    Value* hessian_tagged = hessian(&hessian_temp);
    if (!hessian_tagged) {
        eshkol_error("Failed to compute Hessian for Laplacian");
        return nullptr;
    }
    Value* lap_gen = nullptr;
    BasicBlock* lap_gen_exit = nullptr;
    emitCarrierCombinatorFork(hessian_tagged, nullptr, "eshkol_ad_generic_trace", lap_gen, lap_gen_exit);
    
    // ENHANCED TYPE CHECK: Verify Hessian is a valid tensor (same fix as Jacobian operator)
    Value* hessian_type = tagged_.getType(hessian_tagged);
    Value* hessian_base_type = tagged_.getBaseType(hessian_type);

    Value* hess_is_tensor_ptr = ctx_.builder().CreateICmpEQ(hessian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* hess_is_ad_tensor = ctx_.builder().CreateICmpEQ(hessian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_CALLABLE));
    Value* hess_is_valid = ctx_.builder().CreateOr(hess_is_tensor_ptr, hess_is_ad_tensor);
    
    Function* lap_current_func = ctx_.builder().GetInsertBlock()->getParent();
    BasicBlock* hessian_valid = BasicBlock::Create(ctx_.context(), "lap_hess_valid", lap_current_func);
    BasicBlock* hessian_invalid = BasicBlock::Create(ctx_.context(), "lap_hess_invalid", lap_current_func);
    BasicBlock* lap_final = BasicBlock::Create(ctx_.context(), "lap_final", lap_current_func);
    
    ctx_.builder().CreateCondBr(hess_is_valid, hessian_valid, hessian_invalid);
    
    // Invalid hessian: for a SCALAR-input field the Hessian comes back as a
    // plain double (f''(x)) — the Laplacian of a 1-D field IS that value. Only
    // genuinely non-numeric results fall back to 0.0.
    ctx_.builder().SetInsertPoint(hessian_invalid);
    eshkol_debug("Laplacian: Hessian returned non-tensor type; using scalar f'' if double");
    Value* hess_is_double = ctx_.builder().CreateICmpEQ(hessian_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_DOUBLE));
    Value* zero_lap_result = ctx_.builder().CreateSelect(hess_is_double,
        tagged_.unpackDouble(hessian_tagged), ConstantFP::get(ctx_.doubleType(), 0.0));
    ctx_.builder().CreateBr(lap_final);
    
    // Valid hessian: continue with normal computation
    ctx_.builder().SetInsertPoint(hessian_valid);
    
    // Extract tensor pointer from validated tagged value
    Value* hessian_ptr_int = tagged_.unpackInt64(hessian_tagged);
    Value* hessian_ptr = ctx_.builder().CreateIntToPtr(hessian_ptr_int, ctx_.builder().getPtrTy());
    
    // Extract dimension n from Hessian (it's n×n)
    Value* dims_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), hessian_ptr, 0);
    Value* dims_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dims_field);
    Value* typed_dims_ptr = ctx_.builder().CreatePointerCast(dims_ptr, ctx_.builder().getPtrTy());
    
    Value* n_ptr = ctx_.builder().CreateGEP(ctx_.int64Type(), typed_dims_ptr,
        ConstantInt::get(ctx_.int64Type(), 0));
    Value* n = ctx_.builder().CreateLoad(ctx_.int64Type(), n_ptr);
    
    // Get Hessian elements
    Value* elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), hessian_ptr, 2);
    Value* elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), elements_field);
    Value* typed_elements_ptr = ctx_.builder().CreatePointerCast(elements_ptr, ctx_.builder().getPtrTy());
    
    // Sum diagonal elements: H[0,0] + H[1,1] + ... + H[n-1,n-1]
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();
    BasicBlock* sum_loop_cond = BasicBlock::Create(ctx_.context(), "lap_sum_cond", current_func);
    BasicBlock* sum_loop_body = BasicBlock::Create(ctx_.context(), "lap_sum_body", current_func);
    BasicBlock* sum_loop_exit = BasicBlock::Create(ctx_.context(), "lap_sum_exit", current_func);
    
    Value* sum_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "sum_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), sum_idx);
    
    Value* laplacian_acc = ctx_.builder().CreateAlloca(ctx_.doubleType(), nullptr, "lap_acc");
    ctx_.builder().CreateStore(ConstantFP::get(ctx_.doubleType(), 0.0), laplacian_acc);
    
    ctx_.builder().CreateBr(sum_loop_cond);
    
    ctx_.builder().SetInsertPoint(sum_loop_cond);
    Value* i = ctx_.builder().CreateLoad(ctx_.int64Type(), sum_idx);
    Value* i_less_n = ctx_.builder().CreateICmpULT(i, n);
    ctx_.builder().CreateCondBr(i_less_n, sum_loop_body, sum_loop_exit);
    
    ctx_.builder().SetInsertPoint(sum_loop_body);
    
    // Calculate diagonal index: i*n + i
    Value* linear_idx = ctx_.builder().CreateMul(i, n);
    linear_idx = ctx_.builder().CreateAdd(linear_idx, i);
    
    // Load H[i,i]
    Value* elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(),
        typed_elements_ptr, linear_idx);
    Value* diagonal_elem = ctx_.builder().CreateLoad(ctx_.doubleType(), elem_ptr);
    
    // Add to accumulator
    Value* current_lap = ctx_.builder().CreateLoad(ctx_.doubleType(), laplacian_acc);
    Value* new_lap = ctx_.builder().CreateFAdd(current_lap, diagonal_elem);
    ctx_.builder().CreateStore(new_lap, laplacian_acc);
    
    Value* next_i = ctx_.builder().CreateAdd(i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_i, sum_idx);
    ctx_.builder().CreateBr(sum_loop_cond);
    
    ctx_.builder().SetInsertPoint(sum_loop_exit);
    Value* laplacian_result = ctx_.builder().CreateLoad(ctx_.doubleType(), laplacian_acc);
    ctx_.builder().CreateBr(lap_final);
    
    // Merge valid and invalid paths
    ctx_.builder().SetInsertPoint(lap_final);
    PHINode* lap_result_phi = ctx_.builder().CreatePHI(ctx_.doubleType(), 2, "lap_result");
    lap_result_phi->addIncoming(zero_lap_result, hessian_invalid);
    lap_result_phi->addIncoming(laplacian_result, sum_loop_exit);

    eshkol_info("Laplacian computation complete");
    Value* lap_plain = tagged_.packDouble(lap_result_phi);
    BasicBlock* lap_plain_exit = ctx_.builder().GetInsertBlock();
    BasicBlock* lap_join = BasicBlock::Create(ctx_.context(), "lap_join", lap_plain_exit->getParent());
    ctx_.builder().CreateBr(lap_join);
    ctx_.builder().SetInsertPoint(lap_gen_exit);
    ctx_.builder().CreateBr(lap_join);
    ctx_.builder().SetInsertPoint(lap_join);
    PHINode* lap_all = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "lap_all");
    lap_all->addIncoming(lap_plain, lap_plain_exit);
    lap_all->addIncoming(lap_gen, lap_gen_exit);
    return lap_all;
}


/**
 * @brief Emit IR that computes the directional derivative D_v f = grad(f) . v.
 *
 * Computes the gradient of f at the point, evaluates the direction vector v
 * (converting a (list ...) direction to a Scheme vector, and normalizing Scheme
 * vectors / tensors to a common tensor form), and returns the dot product of the
 * gradient with the direction.
 *
 * @param op ESHKOL_DIRECTIONAL_DERIV_OP with directional_deriv_op.function, .point and .direction.
 * @return Tagged double holding the directional derivative, or nullptr on error.
 */
llvm::Value* AutodiffCodegen::directionalDerivative(const eshkol_operations_t* op) {
    PassModeScope pass_scope(*this);   // ADR-0027: this operator is its own pass
    using namespace llvm;
    if (!op->directional_deriv_op.function || !op->directional_deriv_op.point ||
        !op->directional_deriv_op.direction) {
        eshkol_error("Invalid directional-derivative operation - missing function, point, or direction");
        return nullptr;
    }
    
    eshkol_info("Computing directional derivative");
    
    // Step 1: Compute gradient ∇f
    eshkol_operations_t gradient_temp;
    gradient_temp.op = ESHKOL_GRADIENT_OP;
    gradient_temp.gradient_op.function = op->directional_deriv_op.function;
    gradient_temp.gradient_op.point = op->directional_deriv_op.point;
    
    Value* gradient_tagged = gradient(&gradient_temp);
    if (!gradient_tagged) {
        eshkol_error("Failed to compute gradient for directional derivative");
        return nullptr;
    }
    
    // CRITICAL FIX: Unpack tensor pointer from tagged_value
    Value* gradient_ptr_int = tagged_.unpackInt64(gradient_tagged);
    
    // Step 2: Get direction vector
    Value* direction_val_raw = codegen_ast_callback_(op->directional_deriv_op.direction, callback_context_);
    if (!direction_val_raw) {
        eshkol_error("Failed to evaluate direction vector");
        return nullptr;
    }

    // Tensor literal fix: codegenTensor returns ptr-as-int64; wrap as HEAP_PTR
    Value* direction_val;
    if (direction_val_raw->getType() == ctx_.taggedValueType()) {
        direction_val = direction_val_raw;
    } else if (direction_val_raw->getType()->isIntegerTy(64) &&
               op->directional_deriv_op.direction->type == ESHKOL_TENSOR) {
        direction_val = tagged_.packPtr(direction_val_raw, ESHKOL_VALUE_HEAP_PTR);
    } else if (direction_val_raw->getType()->isIntegerTy(64)) {
        direction_val = tagged_.packInt64(direction_val_raw, true);
    } else if (direction_val_raw->getType()->isDoubleTy()) {
        direction_val = tagged_.packDouble(direction_val_raw);
    } else {
        // direct packing
        direction_val = tagged_.packInt64(direction_val_raw, true);
    }

    Value* dd_gen = nullptr;
    BasicBlock* dd_gen_exit = nullptr;
    emitCarrierCombinatorFork(gradient_tagged, direction_val, "eshkol_ad_generic_dot", dd_gen, dd_gen_exit);

    // Get arena for OALR-compliant tensor allocation
    Value* arena_ptr = ctx_.currentArena();

    // M1 CONSOLIDATION: Handle HEAP_PTR (with subtype dispatch), legacy VECTOR_PTR, and tensor
    Function* current_func = ctx_.builder().GetInsertBlock()->getParent();

    // Effective-direction slot: a (list …) direction is a cons cell and must be
    // converted to a Scheme vector before the scheme-vector path reads it (same
    // cons-misread crash the gradient input had). Vector/tensor directions leave
    // the original value in the slot.
    llvm::IRBuilder<> ddEntry(&current_func->getEntryBlock(), current_func->getEntryBlock().begin());
    Value* dd_dir_slot = ddEntry.CreateAlloca(ctx_.taggedValueType(), nullptr, "dd_dir");
    ctx_.builder().CreateStore(direction_val, dd_dir_slot);

    Value* dir_type = tagged_.getType(direction_val);
    Value* dir_base_type = tagged_.getBaseType(dir_type);

    Value* dd_is_heap_ptr = ctx_.builder().CreateICmpEQ(dir_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));
    Value* dd_is_legacy_vec = ctx_.builder().CreateICmpEQ(dir_base_type,
        ConstantInt::get(ctx_.int8Type(), ESHKOL_VALUE_HEAP_PTR));

    BasicBlock* dd_heap_dispatch = BasicBlock::Create(ctx_.context(), "dd_heap_dispatch", current_func);
    BasicBlock* dd_check_legacy = BasicBlock::Create(ctx_.context(), "dd_check_legacy", current_func);
    BasicBlock* dd_scheme_vector = BasicBlock::Create(ctx_.context(), "dd_scheme_vector", current_func);
    BasicBlock* dd_tensor_input = BasicBlock::Create(ctx_.context(), "dd_tensor_input", current_func);
    BasicBlock* dd_merge_input = BasicBlock::Create(ctx_.context(), "dd_merge_input", current_func);

    ctx_.builder().CreateCondBr(dd_is_heap_ptr, dd_heap_dispatch, dd_check_legacy);

    // HEAP_PTR dispatch - read subtype from header
    ctx_.builder().SetInsertPoint(dd_heap_dispatch);
    Value* dd_heap_ptr_val = tagged_.unpackPtr(direction_val);
    Value* dd_header_ptr = ctx_.builder().CreateGEP(ctx_.int8Type(), dd_heap_ptr_val, ConstantInt::get(ctx_.int64Type(), eshkol::CodegenContext::headerFieldOffset(eshkol::CodegenContext::ObjectHeaderField::Subtype)));
    Value* dd_subtype = ctx_.builder().CreateLoad(ctx_.int8Type(), dd_header_ptr);
    Value* dd_is_vec_subtype = ctx_.builder().CreateICmpEQ(dd_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_VECTOR));
    Value* dd_is_cons_subtype = ctx_.builder().CreateICmpEQ(dd_subtype, ConstantInt::get(ctx_.int8Type(), HEAP_SUBTYPE_CONS));
    BasicBlock* dd_check_cons = BasicBlock::Create(ctx_.context(), "dd_check_cons", current_func);
    BasicBlock* dd_list_to_svec = BasicBlock::Create(ctx_.context(), "dd_list_to_svec", current_func);
    ctx_.builder().CreateCondBr(dd_is_vec_subtype, dd_scheme_vector, dd_check_cons);

    ctx_.builder().SetInsertPoint(dd_check_cons);
    ctx_.builder().CreateCondBr(dd_is_cons_subtype, dd_list_to_svec, dd_tensor_input);

    ctx_.builder().SetInsertPoint(dd_list_to_svec);
    {
        llvm::Function* l2s_fn = ctx_.module().getFunction("eshkol_list_to_svec");
        if (!l2s_fn) {
            llvm::FunctionType* l2s_ty = llvm::FunctionType::get(
                ctx_.builder().getPtrTy(),
                {ctx_.builder().getPtrTy(), ctx_.builder().getPtrTy()}, false);
            l2s_fn = llvm::Function::Create(l2s_ty, llvm::Function::ExternalLinkage,
                "eshkol_list_to_svec", &ctx_.module());
        }
        Value* dd_svec = ctx_.builder().CreateCall(l2s_fn, {arena_ptr, dd_dir_slot});
        Value* dd_svec_int = ctx_.builder().CreatePtrToInt(dd_svec, ctx_.int64Type());
        ctx_.builder().CreateStore(tagged_.packPtr(dd_svec_int, ESHKOL_VALUE_HEAP_PTR), dd_dir_slot);
        ctx_.builder().CreateBr(dd_scheme_vector);
    }

    // Legacy VECTOR_PTR fallback
    ctx_.builder().SetInsertPoint(dd_check_legacy);
    ctx_.builder().CreateCondBr(dd_is_legacy_vec, dd_scheme_vector, dd_tensor_input);

    // SCHEME VECTOR: Convert to tensor format
    ctx_.builder().SetInsertPoint(dd_scheme_vector);

    Value* dd_effective_dir = ctx_.builder().CreateLoad(ctx_.taggedValueType(), dd_dir_slot);
    Value* dd_scheme_vec_ptr_int = tagged_.unpackInt64(dd_effective_dir);
    Value* dd_scheme_vec_ptr = ctx_.builder().CreateIntToPtr(dd_scheme_vec_ptr_int, ctx_.builder().getPtrTy());
    Value* dd_scheme_len_ptr = ctx_.builder().CreateBitCast(dd_scheme_vec_ptr, PointerType::getUnqual(ctx_.context()));
    Value* dd_scheme_len = ctx_.builder().CreateLoad(ctx_.int64Type(), dd_scheme_len_ptr);

    // Allocate tensor
    // Allocate tensor via arena (OALR compliant - no malloc)
    Value* dd_typed_scheme_tensor = ctx_.builder().CreateCall(mem_.getArenaAllocateTensorWithHeader(), {arena_ptr});

    // Set dimensions
    Value* dd_scheme_dims_size = ConstantInt::get(ctx_.int64Type(), sizeof(uint64_t));
    Value* dd_scheme_dims_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, dd_scheme_dims_size});
    Value* dd_typed_scheme_dims = ctx_.builder().CreatePointerCast(dd_scheme_dims_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(dd_scheme_len, dd_typed_scheme_dims);

    ctx_.builder().CreateStore(dd_typed_scheme_dims, ctx_.builder().CreateStructGEP(ctx_.tensorType(), dd_typed_scheme_tensor, 0));
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 1),
        ctx_.builder().CreateStructGEP(ctx_.tensorType(), dd_typed_scheme_tensor, 1));
    ctx_.builder().CreateStore(dd_scheme_len, ctx_.builder().CreateStructGEP(ctx_.tensorType(), dd_typed_scheme_tensor, 3));

    // Allocate and copy elements
    Value* dd_scheme_elems_size = ctx_.builder().CreateMul(dd_scheme_len,
        ConstantInt::get(ctx_.int64Type(), sizeof(double)));
    Value* dd_scheme_elems_ptr = ctx_.builder().CreateCall(mem_.getArenaAllocate(), {arena_ptr, dd_scheme_elems_size});
    Value* dd_typed_scheme_elems = ctx_.builder().CreatePointerCast(dd_scheme_elems_ptr, ctx_.builder().getPtrTy());
    ctx_.builder().CreateStore(dd_typed_scheme_elems, ctx_.builder().CreateStructGEP(ctx_.tensorType(), dd_typed_scheme_tensor, 2));

    // Copy elements loop (extract doubles from tagged values)
    Value* dd_scheme_elem_base = ctx_.builder().CreateGEP(ctx_.int8Type(), dd_scheme_vec_ptr,
        ConstantInt::get(ctx_.int64Type(), 8));
    Value* dd_scheme_elem_base_typed = ctx_.builder().CreateBitCast(dd_scheme_elem_base, PointerType::getUnqual(ctx_.context()));

    BasicBlock* dd_svec_copy_cond = BasicBlock::Create(ctx_.context(), "dd_svec_copy_cond", current_func);
    BasicBlock* dd_svec_copy_body = BasicBlock::Create(ctx_.context(), "dd_svec_copy_body", current_func);
    BasicBlock* dd_svec_copy_done = BasicBlock::Create(ctx_.context(), "dd_svec_copy_done", current_func);

    Value* dd_svec_copy_i = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "dd_svec_copy_i");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), dd_svec_copy_i);
    ctx_.builder().CreateBr(dd_svec_copy_cond);

    ctx_.builder().SetInsertPoint(dd_svec_copy_cond);
    Value* dd_svec_i = ctx_.builder().CreateLoad(ctx_.int64Type(), dd_svec_copy_i);
    Value* dd_svec_cond = ctx_.builder().CreateICmpULT(dd_svec_i, dd_scheme_len);
    ctx_.builder().CreateCondBr(dd_svec_cond, dd_svec_copy_body, dd_svec_copy_done);

    ctx_.builder().SetInsertPoint(dd_svec_copy_body);
    Value* dd_svec_src_ptr = ctx_.builder().CreateGEP(ctx_.taggedValueType(), dd_scheme_elem_base_typed, dd_svec_i);
    Value* dd_svec_tagged_elem = ctx_.builder().CreateLoad(ctx_.taggedValueType(), dd_svec_src_ptr);
    Value* dd_svec_double_val = adPointToDouble(dd_svec_tagged_elem, "directional-derivative");   // ESH-0393
    Value* dd_svec_dst_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(), dd_typed_scheme_elems, dd_svec_i);
    ctx_.builder().CreateStore(dd_svec_double_val, dd_svec_dst_ptr);
    Value* dd_svec_next_i = ctx_.builder().CreateAdd(dd_svec_i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(dd_svec_next_i, dd_svec_copy_i);
    ctx_.builder().CreateBr(dd_svec_copy_cond);

    ctx_.builder().SetInsertPoint(dd_svec_copy_done);
    Value* dd_scheme_tensor_int = ctx_.builder().CreatePtrToInt(dd_typed_scheme_tensor, ctx_.int64Type());
    ctx_.builder().CreateBr(dd_merge_input);
    BasicBlock* dd_scheme_exit = ctx_.builder().GetInsertBlock();

    // TENSOR INPUT: Use as-is
    ctx_.builder().SetInsertPoint(dd_tensor_input);
    Value* dd_tensor_ptr_int = tagged_.unpackInt64(direction_val);
    ctx_.builder().CreateBr(dd_merge_input);
    BasicBlock* dd_tensor_exit = ctx_.builder().GetInsertBlock();

    // MERGE
    ctx_.builder().SetInsertPoint(dd_merge_input);
    PHINode* direction_ptr_int = ctx_.builder().CreatePHI(ctx_.int64Type(), 2, "dd_dir_ptr");
    direction_ptr_int->addIncoming(dd_scheme_tensor_int, dd_scheme_exit);
    direction_ptr_int->addIncoming(dd_tensor_ptr_int, dd_tensor_exit);

    // Step 3: Compute dot product: ∇f · v
    // Use class member ctx_.tensorType() (shared by all tensor operations)

    Value* gradient_ptr = ctx_.builder().CreateIntToPtr(gradient_ptr_int, ctx_.builder().getPtrTy());
    Value* direction_ptr = ctx_.builder().CreateIntToPtr(direction_ptr_int, ctx_.builder().getPtrTy());
    
    // Get gradient elements
    Value* grad_elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), gradient_ptr, 2);
    Value* grad_elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), grad_elements_field);
    Value* typed_grad_elements = ctx_.builder().CreatePointerCast(grad_elements_ptr, ctx_.builder().getPtrTy());
    
    // Get direction elements
    Value* dir_elements_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), direction_ptr, 2);
    Value* dir_elements_ptr = ctx_.builder().CreateLoad(PointerType::getUnqual(ctx_.context()), dir_elements_field);
    Value* typed_dir_elements = ctx_.builder().CreatePointerCast(dir_elements_ptr, ctx_.builder().getPtrTy());
    
    // Get dimension n
    Value* grad_total_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), gradient_ptr, 3);
    Value* n_grad = ctx_.builder().CreateLoad(ctx_.int64Type(), grad_total_field);
    // P1: the dot-product loop below reads both grad[i] and dir[i] for i in
    // [0, n). Bounding by the gradient length alone reads past the direction
    // buffer when the caller passes a shorter direction vector. Clamp the loop
    // to min(n_grad, n_dir) so neither side is read out of bounds.
    Value* dir_total_field = ctx_.builder().CreateStructGEP(ctx_.tensorType(), direction_ptr, 3);
    Value* n_dir = ctx_.builder().CreateLoad(ctx_.int64Type(), dir_total_field);
    Value* n = ctx_.builder().CreateSelect(
        ctx_.builder().CreateICmpULT(n_grad, n_dir), n_grad, n_dir);

    // Compute dot product: sum(grad[i] * dir[i])
    // current_func already defined above
    BasicBlock* dot_loop_cond = BasicBlock::Create(ctx_.context(), "dirderiv_dot_cond", current_func);
    BasicBlock* dot_loop_body = BasicBlock::Create(ctx_.context(), "dirderiv_dot_body", current_func);
    BasicBlock* dot_loop_exit = BasicBlock::Create(ctx_.context(), "dirderiv_dot_exit", current_func);
    
    Value* dot_idx = ctx_.builder().CreateAlloca(ctx_.int64Type(), nullptr, "dot_idx");
    ctx_.builder().CreateStore(ConstantInt::get(ctx_.int64Type(), 0), dot_idx);
    
    Value* dot_acc = ctx_.builder().CreateAlloca(ctx_.doubleType(), nullptr, "dot_acc");
    ctx_.builder().CreateStore(ConstantFP::get(ctx_.doubleType(), 0.0), dot_acc);
    
    ctx_.builder().CreateBr(dot_loop_cond);
    
    ctx_.builder().SetInsertPoint(dot_loop_cond);
    Value* i = ctx_.builder().CreateLoad(ctx_.int64Type(), dot_idx);
    Value* i_less_n = ctx_.builder().CreateICmpULT(i, n);
    ctx_.builder().CreateCondBr(i_less_n, dot_loop_body, dot_loop_exit);
    
    ctx_.builder().SetInsertPoint(dot_loop_body);
    
    // Load grad[i]
    Value* grad_elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(),
        typed_grad_elements, i);
    Value* grad_elem = ctx_.builder().CreateLoad(ctx_.doubleType(), grad_elem_ptr);
    
    // Load dir[i]
    Value* dir_elem_ptr = ctx_.builder().CreateGEP(ctx_.doubleType(),
        typed_dir_elements, i);
    Value* dir_elem = ctx_.builder().CreateLoad(ctx_.doubleType(), dir_elem_ptr);
    
    // Multiply and accumulate
    Value* prod = ctx_.builder().CreateFMul(grad_elem, dir_elem);
    Value* current_dot = ctx_.builder().CreateLoad(ctx_.doubleType(), dot_acc);
    Value* new_dot = ctx_.builder().CreateFAdd(current_dot, prod);
    ctx_.builder().CreateStore(new_dot, dot_acc);
    
    Value* next_i = ctx_.builder().CreateAdd(i, ConstantInt::get(ctx_.int64Type(), 1));
    ctx_.builder().CreateStore(next_i, dot_idx);
    ctx_.builder().CreateBr(dot_loop_cond);
    
    ctx_.builder().SetInsertPoint(dot_loop_exit);
    Value* result = ctx_.builder().CreateLoad(ctx_.doubleType(), dot_acc);

    eshkol_info("Directional derivative computation complete");
    Value* dd_plain = tagged_.packDouble(result);
    BasicBlock* dd_plain_exit = ctx_.builder().GetInsertBlock();
    BasicBlock* dd_join = BasicBlock::Create(ctx_.context(), "dd_join", dd_plain_exit->getParent());
    ctx_.builder().CreateBr(dd_join);
    ctx_.builder().SetInsertPoint(dd_gen_exit);
    ctx_.builder().CreateBr(dd_join);
    ctx_.builder().SetInsertPoint(dd_join);
    PHINode* dd_all = ctx_.builder().CreatePHI(ctx_.taggedValueType(), 2, "dd_all");
    dd_all->addIncoming(dd_plain, dd_plain_exit);
    dd_all->addIncoming(dd_gen, dd_gen_exit);
    return dd_all;
}


// ═══════════════════════════════════════════════════════════════════════════
// CAPTURE RESOLUTION — Extracted from llvm_codegen.cpp
// ═══════════════════════════════════════════════════════════════════════════

std::vector<llvm::Value*> AutodiffCodegen::loadCapturesForAutodiff(
    llvm::Function* func_ptr, const std::string& context_name,
    const eshkol_ast_t* func_ast) {
    std::vector<llvm::Value*> capture_args;

    llvm::FunctionType* func_type = func_ptr->getFunctionType();
    if (func_type->getNumParams() <= 1) {
        return capture_args; // No captures
    }

    // Respect user arity: for `(define (f x y z) ...)` all three params
    // are user arguments, not captures. Look up the arity table (strip the
    // REPL __rv<n> suffix as elsewhere) and return empty when every parameter
    // is user-provided, instead of manufacturing null captures.
    uint64_t declared_arity = 0;
    if (adDeclaredUserArity(func_ptr, declared_arity)) {
        if (declared_arity >= func_type->getNumParams()) return capture_args;
        appendDifferentiandCaptures(func_ast, func_ptr, declared_arity, capture_args, context_name);
        return capture_args;
    }
    std::string lambda_name = func_ptr->getName().str();
    if (function_arity_table_) {
        std::string arity_key = lambda_name;
        auto rv_pos = arity_key.rfind("__rv");
        if (rv_pos != std::string::npos &&
            rv_pos + 4 < arity_key.size() &&
            arity_key.find_first_not_of("0123456789", rv_pos + 4) == std::string::npos) {
            arity_key.erase(rv_pos);
        }
        auto arity_it = function_arity_table_->find(arity_key);
        if (arity_it != function_arity_table_->end()) {
            uint64_t user_arity = arity_it->second;
            if (user_arity >= func_type->getNumParams()) {
                return capture_args; // no captures — all params are user args
            }
        }
    }

    appendDifferentiandCaptures(func_ast, func_ptr, 1, capture_args, context_name);
    return capture_args;
}

/**
 * @brief Append closure-capture arguments to a gradient/AD call so the callee gets its free variables.
 *
 * The parameters of @p func_ptr beyond the arguments already in @p call_args
 * are its capture parameters; appendDifferentiandCaptures() supplies them.
 *
 * @param func_ptr The callee lambda whose captures must be supplied.
 * @param call_args In/out argument list, extended in place with capture pointers.
 * @param context_label Label used in diagnostic messages.
 * @param func_ast The differentiand expression the callee was resolved from.
 */
void AutodiffCodegen::resolveGradientCaptures(
    llvm::Function* func_ptr,
    std::vector<llvm::Value*>& call_args,
    const std::string& context_label,
    const eshkol_ast_t* func_ast) {
    if (func_ptr->getFunctionType()->getNumParams() <= call_args.size()) return;
    appendDifferentiandCaptures(func_ast, func_ptr, call_args.size(), call_args,
                                "gradient (" + context_label + ")");
}

/**
 * @brief Capture-pointer arguments read from a named differentiand's closure object.
 *
 * Evaluates @p func_ast (a reference to a closure) at the current insert point
 * and returns pointers to the capture slots of the closure's environment, in
 * the callee's capture-parameter order (closure_capture_scope.h). Returns an
 * empty vector when the expression does not evaluate to a tagged closure
 * value, e.g. a local define whose captures live in module-level cells.
 */
std::vector<llvm::Value*> AutodiffCodegen::differentiandEnvironmentCaptures(
    const eshkol_ast_t* func_ast, llvm::Function* func_ptr,
    size_t first_capture_param) {
    using namespace llvm;
    if (!func_ast || !func_ptr || !codegen_ast_callback_) return {};
    Value* v = codegen_ast_callback_(func_ast, callback_context_);
    if (!v) return {};
    if (v->getType()->isPointerTy() && !isa<Function>(v)) {
        v = ctx_.builder().CreateLoad(ctx_.taggedValueType(), v, "differentiand_value");
    }
    if (v->getType() != ctx_.taggedValueType()) return {};
    Value* closure_ptr = ctx_.builder().CreateIntToPtr(
        tagged_.unpackInt64(v), ctx_.ptrType(), "differentiand_closure");
    return emitClosureCaptureArguments(ctx_.builder(), ctx_.taggedValueType(),
                                       closure_ptr, func_ptr, first_capture_param);
}

/**
 * @brief Append the capture arguments of a statically resolved differentiand.
 *
 * Every AD operator that calls a differentiand's llvm::Function directly
 * (derivative, derivative-n, taylor, gradient, jacobian, hessian, and through
 * them divergence, curl, laplacian and the directional derivative) must pass
 * one pointer per capture parameter. This is the single place that decides
 * where each pointer comes from, in this order:
 *
 *   1. A module-level cell registered under `<lambda>_capture_<var>` (a local
 *      define's captures).
 *   2. For a NAMED differentiand (anything but an inline lambda), the capture
 *      slot of the closure object the name evaluates to. The closure is the
 *      only authority on what it captured: re-resolving the free variable's
 *      NAME here finds whatever that name means at the AD call site, which
 *      may be an argument of an enclosing function (invalid IR) or a binding
 *      that shadows the captured one (a wrong value).
 *   3. For an inline lambda, which was just created at this site, the free
 *      variable's name resolves to the same binding the lambda captured:
 *      local table first, then global (ESH-0070 / task #114), then the REPL
 *      capture registry.
 *
 * A resolved value must belong to the function being emitted
 * (valueUsableInFunction). One that belongs to an enclosing function is
 * reached through the current function's own capture parameter when it has
 * one; otherwise this reports the variable, the owning function and the
 * source location, marks the module as failed, and returns false, instead of
 * emitting IR that refers to another function.
 *
 * The chosen storage is then passed in the callee's single-load convention:
 * a `<var>_cap` / `captured_<var>` pointer forwards as-is (ESH-0070,
 * ESH-0117, #296); a value-typed binding is copied into an entry-block slot;
 * a TCO loop alloca's current value is copied (ESH-0221); any other pointer
 * storage is packed as a mutable-capture pointer marker.
 *
 * @param func_ast the differentiand expression @p func_ptr was resolved from.
 * @param func_ptr the callee.
 * @param first_capture_param index of the callee's first capture parameter.
 * @param out argument vector the capture pointers are appended to.
 * @param what operator name used in diagnostics.
 * @return false if a capture could not be supplied from the current function.
 */
bool AutodiffCodegen::appendDifferentiandCaptures(
    const eshkol_ast_t* func_ast, llvm::Function* func_ptr,
    size_t first_capture_param, std::vector<llvm::Value*>& out,
    const std::string& what) {
    using namespace llvm;
    if (!func_ptr) return true;
    size_t total_params = func_ptr->getFunctionType()->getNumParams();
    if (total_params <= first_capture_param) return true;
    size_t num_captures = total_params - first_capture_param;
    std::string lambda_name = func_ptr->getName().str();
    BasicBlock* insert_bb = ctx_.builder().GetInsertBlock();
    Function* current_func = insert_bb ? insert_bb->getParent() : nullptr;

    // REPL MODE: capture names come from the registry (an external
    // declaration may carry no parameter names).
    std::vector<std::string> capture_names;
    if (repl_mode_enabled_ && *repl_mode_enabled_) {
        std::lock_guard<std::mutex> lock(*repl_mutex_);
        auto captures_it = repl_lambda_captures_->find(lambda_name);
        if (captures_it != repl_lambda_captures_->end()) {
            capture_names = captures_it->second;
        }
    }

    const bool named_differentiand =
        func_ast && !(func_ast->type == ESHKOL_OP &&
                      func_ast->operation.op == ESHKOL_LAMBDA_OP);
    std::vector<Value*> environment_captures;
    bool environment_evaluated = false;

    auto find_in = [](std::unordered_map<std::string, Value*>* table,
                      const std::string& key) -> Value* {
        if (!table) return nullptr;
        auto it = table->find(key);
        return (it != table->end()) ? it->second : nullptr;
    };
    auto entry_slot = [&](const std::string& name) -> Value* {
        if (!current_func) {
            return ctx_.builder().CreateAlloca(ctx_.taggedValueType(), nullptr, name);
        }
        IRBuilder<> entry_builder(&current_func->getEntryBlock(),
                                  current_func->getEntryBlock().begin());
        return entry_builder.CreateAlloca(ctx_.taggedValueType(), nullptr, name);
    };

    bool ok = true;
    for (size_t ci = 0; ci < num_captures; ++ci) {
        size_t param_index = first_capture_param + ci;
        std::string var_name;
        if (ci < capture_names.size()) {
            var_name = capture_names[ci];
        } else {
            var_name = func_ptr->getArg(param_index)->getName().str();
            if (var_name.rfind("captured_", 0) == 0) var_name = var_name.substr(9);
        }
        const std::string capture_key = lambda_name + "_capture_" + var_name;

        // 1. Module-level capture cell of a local define.
        Value* storage = find_in(global_symbol_table_, capture_key);
        if (!storage) storage = find_in(symbol_table_, capture_key);
        if (storage && !valueUsableInFunction(storage, current_func)) storage = nullptr;

        // 2. A named differentiand's captures are its closure's.
        if (!storage && named_differentiand) {
            if (!environment_evaluated) {
                environment_evaluated = true;
                environment_captures = differentiandEnvironmentCaptures(
                    func_ast, func_ptr, first_capture_param);
            }
            if (ci < environment_captures.size()) {
                out.push_back(environment_captures[ci]);
                continue;
            }
        }

        // 3. The free variable's name, local first (ESH-0070 / task #114).
        if (!storage) {
            storage = find_in(symbol_table_, var_name);
            if (!storage) storage = find_in(global_symbol_table_, var_name);
        }

        // REPL MODE: an external declaration for a capture global.
        if (!storage && repl_mode_enabled_ && *repl_mode_enabled_) {
            std::lock_guard<std::mutex> lock(*repl_mutex_);
            if (repl_symbol_addresses_->find(capture_key) != repl_symbol_addresses_->end()) {
                GlobalVariable* capture_global = ctx_.module().getGlobalVariable(capture_key);
                if (!capture_global) {
                    capture_global = new GlobalVariable(
                        ctx_.module(), ctx_.taggedValueType(), false,
                        GlobalValue::ExternalLinkage, nullptr, capture_key);
                }
                Value* ptr_int = ctx_.builder().CreatePtrToInt(capture_global, ctx_.int64Type());
                Value* slot = entry_slot(var_name + "_ad_capture_storage");
                ctx_.builder().CreateStore(tagged_.packInt64(ptr_int, true), slot);
                out.push_back(slot);
                continue;
            }
        }

        if (!storage) {
            // A capture with no storage is a compile error: the callee would
            // dereference whatever cell it was handed.
            eshkol_error("%s: captured variable '%s' of '%s' is not reachable from "
                         "the function being emitted%s",
                         what.c_str(), var_name.c_str(), lambda_name.c_str(),
                         captureDiagnosticLocation(func_ast).c_str());
            ctx_.markFatalCodegenError();
            out.push_back(ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())));
            ok = false;
            continue;
        }

        // Scope rule: the value must belong to the function being emitted.
        if (!valueUsableInFunction(storage, current_func)) {
            Value* own = currentFunctionCapturePointer(current_func, var_name);
            if (!own) {
                eshkol_error("%s: captured variable '%s' of '%s' resolved to a value "
                             "of function '%s' while emitting '%s'%s; it is not "
                             "reachable from the function being emitted",
                             what.c_str(), var_name.c_str(), lambda_name.c_str(),
                             valueOwnerName(storage).c_str(),
                             current_func ? current_func->getName().str().c_str() : "<none>",
                             captureDiagnosticLocation(func_ast).c_str());
                ctx_.markFatalCodegenError();
                out.push_back(ConstantPointerNull::get(PointerType::getUnqual(ctx_.context())));
                ok = false;
                continue;
            }
            storage = own;
        }

        // A named-let forward ("<var>_cap") or a transitive closure capture
        // ("captured_<var>") already points at the slot in the callee's
        // single-load convention: forward it (ESH-0070, ESH-0117, #296).
        if (auto* arg = dyn_cast<Argument>(storage)) {
            // A named-let capture parameter that closures share by pointer
            // (codegenNamedLet marks it) takes the pointer-marker convention
            // below, exactly as the closure built from it would.
            const bool shared_cell = arg->getParent() &&
                arg->getParent()->getAttributes()
                    .getParamAttr(arg->getArgNo(), "eshkol.shared-cell").isValid();
            if (!shared_cell && arg->getType()->isPointerTy() &&
                (arg->getName() == (var_name + "_cap") ||
                 arg->getName() == ("captured_" + var_name))) {
                out.push_back(storage);
                continue;
            }
        }
        if (!storage->getType()->isPointerTy()) {
            // A value-typed binding (e.g. a tagged_value parameter).
            Value* slot = entry_slot(var_name + "_ad_capture_value");
            ctx_.builder().CreateStore(storage, slot);
            out.push_back(slot);
            continue;
        }
        if (isTcoLoopAlloca(storage)) {
            // ESH-0221: a TCO loop-carried parameter is captured by value.
            Value* current = ctx_.builder().CreateLoad(ctx_.taggedValueType(), storage);
            Value* slot = entry_slot(var_name + "_ad_capture_tco_value");
            ctx_.builder().CreateStore(current, slot);
            out.push_back(slot);
            continue;
        }
        // Mutable storage: pass a pointer marker {INT64, ptrtoint(storage)}.
        Value* ptr_int = ctx_.builder().CreatePtrToInt(storage, ctx_.int64Type());
        Value* slot = entry_slot(var_name + "_ad_capture_storage");
        ctx_.builder().CreateStore(tagged_.packInt64(ptr_int, true), slot);
        out.push_back(slot);
    }
    return ok;
}

/**
 * @brief Allocate a fresh reverse-mode AD tape in the current arena.
 *
 * @return Pointer to the new tape, or a null pointer if the arena or tape
 *         allocator is unavailable.
 */

} // namespace eshkol

#endif // ESHKOL_LLVM_BACKEND_ENABLED
