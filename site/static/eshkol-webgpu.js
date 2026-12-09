/*
 * Eshkol WebGPU compute backend.
 *
 * This is the WASM-target sibling of lib/backend/gpu/gpu_memory.mm (Metal) and
 * lib/backend/gpu/gpu_memory_cuda.cpp (CUDA). It implements the same dispatch
 * seam that generated code calls -- eshkol_matmul_dispatch and the
 * eshkol_gpu_*_f64 compute entry points -- so a WASM program reaches the GPU
 * through the ORDINARY dispatch predicate (eshkol_gpu_should_use: active
 * backend + element-count threshold), not through a browser-special path.
 *
 * PRECISION. WGSL has no f64 type. The f64 entry points are served by sf64:
 * IEEE 754 binary64 arithmetic carried out on the integer bit pattern, the
 * WGSL sibling of the Metal backend's metal_softfloat.h. It uses the same
 * ESHKOL_GPU_PRECISION tier vocabulary as the native backends (see
 * docs/breakdown/RUNTIME_CONFIGURATION.md):
 *
 *   exact : sf64, correctly rounded add/sub/mul/div. THE DEFAULT, as on the
 *           native backends. GEMM and elementwise results are bit-identical
 *           to the CPU path; reductions differ only by block reassociation.
 *   high  : served by the same sf64 kernels, which meet the ~48-bit contract.
 *   fast  : plain f32, ~24 bits, admitted only with an explicit gate
 *           tolerance >= 1e-6.
 *
 * All 15 elementwise operations (including exp/log/sin/cos/tanh/sigmoid/sqrt)
 * are served by sf64 kernels on exact/high tiers. Operations without a kernel
 * for the active tier are refused by supportsOperation() and fall back to CPU.
 *
 * ASYNC. WebGPU readback is unavoidably asynchronous (mapAsync). Eshkol's
 * runtime is synchronous C compiled to wasm32. The bridge is JSPI
 * (WebAssembly.Suspending / WebAssembly.promising): the GPU imports are marked
 * suspending and the entry export is marked promising, so wasm blocks on the
 * GPU without any rewriting of the module. See attachTo() below. Where JSPI is
 * absent the GPU imports are installed as synchronous CPU implementations and
 * dispatchCount stays 0 -- callers detect that and report SKIP, never a silent
 * pass.
 *
 */

(function (root, factory) {
    'use strict';
    const mod = factory();
    if (typeof module === 'object' && module.exports) module.exports = mod;
    root.EshkolWebGPU = mod;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
    'use strict';

    /* Must match EshkolGPUBackend in inc/eshkol/backend/gpu/gpu_memory.h */
    const ESHKOL_GPU_NONE = 0;
    const ESHKOL_GPU_WEBGPU = 4;

    /* Must match EshkolElementwiseOp in gpu_memory.h */
    const ELEM = {
        ADD: 0, SUB: 1, MUL: 2, DIV: 3, NEG: 4, ABS: 5, EXP: 6, LOG: 7,
        SIN: 8, COS: 9, TANH: 10, RELU: 11, SIGMOID: 12, SQRT: 13, RECIPROCAL: 14
    };
    /* Must match EshkolReduceOp in gpu_memory.h */
    const REDUCE = { SUM: 0, PROD: 1, MIN: 2, MAX: 3, MEAN: 4 };

    /* Same default as g_gpu_threshold in all three native backends. */
    const DEFAULT_THRESHOLD = 100000;

    const REDUCE_BLOCK = 256;
    const REDUCE_WORKGROUP = 64;
    const REDUCE_MAX_BLOCKS = 4096;
    const GEMM_TILE = 8;
    const ELEM_WORKGROUP = 64;
    const GPU_GATE_TOL = 1e-9;
    /* Plain f32 has about seven decimal digits of relative precision. A
     * tolerance just above the f64 gate is not an honest f32 contract. */
    const FAST_GATE_TOL = 1e-6;
    const PRECISION_TIERS = new Set(['exact', 'high', 'fast']);

    /* ===================== WGSL ===================== */

    /* sf64: IEEE 754 binary64 arithmetic on integer words. WGSL has no f64,
     * and float tricks (double-float pairs) are defeated by shader compilers
     * that reassociate f32 arithmetic. Integer arithmetic cannot be
     * reassociated, so this is the WGSL sibling of the Metal backend's
     * metal_softfloat.h: each f64 is its raw bit pattern as vec2<u32>
     * (x = low word, y = high word, which is the little-endian layout of a
     * Float64Array, so operands are uploaded without any conversion).
     * add/sub/mul/div are correctly rounded (round-to-nearest-even) including
     * subnormals, signed zeros, infinities and NaN, following the Berkeley
     * SoftFloat algorithms. */
    const WGSL_SF64 = `
fn u64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}
fn u64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}
fn u64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}
fn u64_zero(a: vec2<u32>) -> bool { return (a.x | a.y) == 0u; }
fn u64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}
fn u64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}
/* Right shift that ORs every shifted-out bit into bit 0 (sticky). */
fn u64_shr_jam(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(select(0u, 1u, !u64_zero(a)), 0u); }
    let r = u64_shr(a, n);
    let back = u64_shl(r, n);
    let lost = back.x != a.x || back.y != a.y;
    return vec2<u32>(r.x | select(0u, 1u, lost), r.y);
}
fn u64_clz(a: vec2<u32>) -> u32 {
    if (a.y != 0u) { return countLeadingZeros(a.y); }
    return 32u + countLeadingZeros(a.x);
}
fn mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu; let a1 = a >> 16u;
    let b0 = b & 0xFFFFu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    return vec2<u32>((p00 & 0xFFFFu) | (mid << 16u),
                     p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u));
}
struct U128 { hi: vec2<u32>, lo: vec2<u32> };
fn mul64(a: vec2<u32>, b: vec2<u32>) -> U128 {
    let p0 = mul32(a.x, b.x);
    let p1 = mul32(a.x, b.y);
    let p2 = mul32(a.y, b.x);
    let p3 = mul32(a.y, b.y);
    let t1 = p0.y + p1.x;
    let w1 = t1 + p2.x;
    let c1 = select(0u, 1u, t1 < p0.y) + select(0u, 1u, w1 < t1);
    let t2 = p1.y + p2.y;
    let t3 = t2 + p3.x;
    let w2 = t3 + c1;
    let c2 = select(0u, 1u, t2 < p1.y) + select(0u, 1u, t3 < t2) + select(0u, 1u, w2 < t3);
    return U128(vec2<u32>(w2, p3.y + c2), vec2<u32>(p0.x, w1));
}

fn f64_exp_bits(a: vec2<u32>) -> u32 { return (a.y >> 20u) & 0x7FFu; }
fn f64_frac(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0xFFFFFu); }
fn f64_neg_bit(a: vec2<u32>) -> bool { return (a.y >> 31u) != 0u; }
fn f64_is_nan(a: vec2<u32>) -> bool { return f64_exp_bits(a) == 0x7FFu && !u64_zero(f64_frac(a)); }
fn f64_is_inf(a: vec2<u32>) -> bool { return f64_exp_bits(a) == 0x7FFu && u64_zero(f64_frac(a)); }
fn f64_is_zero(a: vec2<u32>) -> bool { return a.x == 0u && (a.y & 0x7FFFFFFFu) == 0u; }
fn f64_nan(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(a)) { return vec2<u32>(a.x, a.y | 0x80000u); }
    return vec2<u32>(b.x, b.y | 0x80000u);
}
fn f64_signed(neg: bool, bits_hi: u32) -> vec2<u32> {
    return vec2<u32>(0u, bits_hi | select(0u, 0x80000000u, neg));
}
fn f64_qnan() -> vec2<u32> { return vec2<u32>(0u, 0x7FF80000u); }
fn f64_neg(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y ^ 0x80000000u); }
fn f64_abs(a: vec2<u32>) -> vec2<u32> { return vec2<u32>(a.x, a.y & 0x7FFFFFFFu); }

/* Berkeley roundPackToF64: sig has its leading bit at bit 62 and exp is the
 * biased exponent minus one; the pack ADDS the significand so a carry out of
 * the implicit bit (or a subnormal rounding up to normal) bumps the exponent. */
fn f64_round_pack(neg: bool, exp_in: i32, sig_in: vec2<u32>) -> vec2<u32> {
    var e = exp_in;
    var sig = sig_in;
    if (e < 0) {
        sig = u64_shr_jam(sig, u32(min(-e, 64)));
        e = 0;
    } else if (e >= 0x7FD) {
        if (e > 0x7FD || !u64_lt(u64_add(sig, vec2<u32>(0x200u, 0u)), vec2<u32>(0u, 0x80000000u))) {
            return f64_signed(neg, 0x7FF00000u);
        }
    }
    let round_bits = sig.x & 0x3FFu;
    sig = u64_shr(u64_add(sig, vec2<u32>(0x200u, 0u)), 10u);
    if (round_bits == 0x200u) { sig.x = sig.x & 0xFFFFFFFEu; }
    if (u64_zero(sig)) { e = 0; }
    return u64_add(vec2<u32>(0u, (select(0u, 0x80000000u, neg)) | (u32(e) << 20u)), sig);
}

fn f64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let na = f64_neg_bit(a); let nb = f64_neg_bit(b);
    let ea = f64_exp_bits(a); let eb = f64_exp_bits(b);
    if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }
    if (ea == 0x7FFu) {
        if (eb == 0x7FFu && na != nb) { return f64_qnan(); }
        return a;
    }
    if (eb == 0x7FFu) { return b; }
    let za = f64_is_zero(a); let zb = f64_is_zero(b);
    if (za && zb) { return f64_signed(na && nb, 0u); }
    if (za) { return b; }
    if (zb) { return a; }
    var fa = f64_frac(a); var fb = f64_frac(b);
    var xa = i32(ea); var xb = i32(eb);
    if (ea == 0u) { xa = 1; } else { fa.y = fa.y | 0x100000u; }
    if (eb == 0u) { xb = 1; } else { fb.y = fb.y | 0x100000u; }
    fa = u64_shl(fa, 10u);
    fb = u64_shl(fb, 10u);
    var ez = xa;
    if (xa > xb) { fb = u64_shr_jam(fb, u32(xa - xb)); }
    else if (xb > xa) { fa = u64_shr_jam(fa, u32(xb - xa)); ez = xb; }
    var nz = na;
    var fz: vec2<u32>;
    if (na == nb) {
        fz = u64_add(fa, fb);
        if (fz.y >= 0x80000000u) { fz = u64_shr_jam(fz, 1u); ez = ez + 1; }
    } else {
        if (u64_lt(fa, fb)) { nz = nb; fz = u64_sub(fb, fa); }
        else if (u64_lt(fb, fa)) { fz = u64_sub(fa, fb); }
        else { return vec2<u32>(0u, 0u); }
        let sh = i32(u64_clz(fz)) - 1;
        if (sh > 0) { fz = u64_shl(fz, u32(sh)); ez = ez - sh; }
    }
    return f64_round_pack(nz, ez - 1, fz);
}

/* Normalise a nonzero finite operand: significand with its leading bit at
 * bit 52, and the matching (possibly < 1) biased exponent. */
struct Norm { sig: vec2<u32>, e: i32 };
fn f64_norm(a: vec2<u32>) -> Norm {
    let ea = f64_exp_bits(a);
    var f = f64_frac(a);
    if (ea == 0u) {
        let s = u64_clz(f) - 11u;
        return Norm(u64_shl(f, s), 1 - i32(s));
    }
    f.y = f.y | 0x100000u;
    return Norm(f, i32(ea));
}

fn f64_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let nz = f64_neg_bit(a) != f64_neg_bit(b);
    if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }
    if (f64_exp_bits(a) == 0x7FFu) {
        if (f64_is_zero(b)) { return f64_qnan(); }
        return f64_signed(nz, 0x7FF00000u);
    }
    if (f64_exp_bits(b) == 0x7FFu) {
        if (f64_is_zero(a)) { return f64_qnan(); }
        return f64_signed(nz, 0x7FF00000u);
    }
    if (f64_is_zero(a) || f64_is_zero(b)) { return f64_signed(nz, 0u); }
    let ma = f64_norm(a); let mb = f64_norm(b);
    var ez = ma.e + mb.e - 0x3FF;
    let prod = mul64(u64_shl(ma.sig, 10u), u64_shl(mb.sig, 11u));
    var fz = prod.hi;
    if (!u64_zero(prod.lo)) { fz.x = fz.x | 1u; }
    if (fz.y < 0x40000000u) { ez = ez - 1; fz = u64_shl(fz, 1u); }
    return f64_round_pack(nz, ez, fz);
}

fn f64_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let nz = f64_neg_bit(a) != f64_neg_bit(b);
    if (f64_is_nan(a) || f64_is_nan(b)) { return f64_nan(a, b); }
    if (f64_exp_bits(a) == 0x7FFu) {
        if (f64_exp_bits(b) == 0x7FFu) { return f64_qnan(); }
        return f64_signed(nz, 0x7FF00000u);
    }
    if (f64_exp_bits(b) == 0x7FFu) { return f64_signed(nz, 0u); }
    if (f64_is_zero(b)) {
        if (f64_is_zero(a)) { return f64_qnan(); }
        return f64_signed(nz, 0x7FF00000u);
    }
    if (f64_is_zero(a)) { return f64_signed(nz, 0u); }
    let ma = f64_norm(a); let mb = f64_norm(b);
    var ez = ma.e - mb.e + 0x3FE;
    var rem = ma.sig;
    if (u64_lt(rem, mb.sig)) { ez = ez - 1; rem = u64_shl(rem, 1u); }
    var q = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 63u; i = i + 1u) {
        q = u64_shl(q, 1u);
        if (!u64_lt(rem, mb.sig)) { rem = u64_sub(rem, mb.sig); q.x = q.x | 1u; }
        rem = u64_shl(rem, 1u);
    }
    if (!u64_zero(rem)) { q.x = q.x | 1u; }
    return f64_round_pack(nz, ez, q);
}

/* IEEE a < b: false when either is NaN; -0 and +0 compare equal. */
fn f64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (f64_is_nan(a) || f64_is_nan(b)) { return false; }
    if (f64_is_zero(a) && f64_is_zero(b)) { return false; }
    let na = f64_neg_bit(a); let nb = f64_neg_bit(b);
    if (na != nb) { return na; }
    if (na) { return u64_lt(f64_abs(b), f64_abs(a)); }
    return u64_lt(f64_abs(a), f64_abs(b));
}
fn f64_gt(a: vec2<u32>, b: vec2<u32>) -> bool { return f64_lt(b, a); }
fn f64_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (f64_is_nan(a) || f64_is_nan(b)) { return false; }
    return !f64_lt(a, b);
}
fn f64_le(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (f64_is_nan(a) || f64_is_nan(b)) { return false; }
    return !f64_lt(b, a);
}
fn f64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> { return f64_add(a, f64_neg(b)); }
fn f64_nan3(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(a)) { return vec2<u32>(a.x, a.y | 0x80000u); }
    if (f64_is_nan(b)) { return vec2<u32>(b.x, b.y | 0x80000u); }
    return vec2<u32>(c.x, c.y | 0x80000u);
}

/* 128-bit unsigned helpers for exact IEEE-754 FMA. */
fn u128_zero(a: U128) -> bool { return u64_zero(a.hi) && u64_zero(a.lo); }
fn u128_lt(a: U128, b: U128) -> bool {
    if (a.hi.y != b.hi.y) { return a.hi.y < b.hi.y; }
    if (a.hi.x != b.hi.x) { return a.hi.x < b.hi.x; }
    if (a.lo.y != b.lo.y) { return a.lo.y < b.lo.y; }
    return a.lo.x < b.lo.x;
}
fn u128_eq(a: U128, b: U128) -> bool {
    return a.hi.y == b.hi.y && a.hi.x == b.hi.x && a.lo.y == b.lo.y && a.lo.x == b.lo.x;
}
fn u128_add(a: U128, b: U128) -> U128 {
    let lo = u64_add(a.lo, b.lo);
    let carry = select(0u, 1u, u64_lt(lo, a.lo));
    let hi = u64_add(u64_add(a.hi, b.hi), vec2<u32>(carry, 0u));
    return U128(hi, lo);
}
fn u128_sub(a: U128, b: U128) -> U128 {
    let lo = u64_sub(a.lo, b.lo);
    let borrow = select(0u, 1u, u64_lt(a.lo, b.lo));
    let hi = u64_sub(u64_sub(a.hi, b.hi), vec2<u32>(borrow, 0u));
    return U128(hi, lo);
}
fn u128_clz(a: U128) -> u32 {
    if (!u64_zero(a.hi)) { return u64_clz(a.hi); }
    return 64u + u64_clz(a.lo);
}
fn u128_shl(a: U128, n: u32) -> U128 {
    if (n == 0u) { return a; }
    if (n >= 128u) { return U128(vec2<u32>(0u, 0u), vec2<u32>(0u, 0u)); }
    if (n >= 64u) { return U128(u64_shl(a.lo, n - 64u), vec2<u32>(0u, 0u)); }
    let hi_part = u64_shl(a.hi, n);
    let lo_spill = u64_shr(a.lo, 64u - n);
    return U128(vec2<u32>(hi_part.x | lo_spill.x, hi_part.y | lo_spill.y), u64_shl(a.lo, n));
}
fn u128_shr_jam(a: U128, n: u32) -> U128 {
    if (n == 0u) { return a; }
    if (n >= 128u) {
        return U128(vec2<u32>(0u, 0u), vec2<u32>(select(0u, 1u, !u128_zero(a)), 0u));
    }
    if (n >= 64u) {
        var lo = u64_shr_jam(a.hi, n - 64u);
        if (!u64_zero(a.lo)) { lo.x = lo.x | 1u; }
        return U128(vec2<u32>(0u, 0u), lo);
    }
    let hi = u64_shr(a.hi, n);
    let hi_spill = u64_shl(a.hi, 64u - n);
    let lo_shifted = u64_shr_jam(a.lo, n);
    return U128(hi, vec2<u32>(lo_shifted.x | hi_spill.x, lo_shifted.y | hi_spill.y));
}

/* Correctly rounded IEEE-754 fused multiply-add: a * b + c (0 ULP). */
fn f64_fma(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(a) || f64_is_nan(b) || f64_is_nan(c)) { return f64_nan3(a, b, c); }
    let na = f64_neg_bit(a);
    let nb = f64_neg_bit(b);
    let nc = f64_neg_bit(c);
    let np = na != nb;
    let ea = f64_exp_bits(a);
    let eb = f64_exp_bits(b);
    let ec = f64_exp_bits(c);
    if (ea == 0x7FFu) {
        if (f64_is_zero(b)) { return f64_qnan(); }
        if (ec == 0x7FFu && np != nc) { return f64_qnan(); }
        return f64_signed(np, 0x7FF00000u);
    }
    if (eb == 0x7FFu) {
        if (f64_is_zero(a)) { return f64_qnan(); }
        if (ec == 0x7FFu && np != nc) { return f64_qnan(); }
        return f64_signed(np, 0x7FF00000u);
    }
    if (ec == 0x7FFu) { return c; }
    if (f64_is_zero(a) || f64_is_zero(b)) {
        if (f64_is_zero(c)) { return f64_signed(np && nc, 0u); }
        return c;
    }
    if (f64_is_zero(c)) { return f64_mul(a, b); }

    let ma = f64_norm(a);
    let mb = f64_norm(b);
    let mc = f64_norm(c);
    var expP = ma.e + mb.e - 0x3FF;
    var P = mul64(u64_shl(ma.sig, 11u), u64_shl(mb.sig, 11u));
    if ((P.hi.y & 0x80000000u) != 0u) {
        P = u128_shr_jam(P, 1u);
        expP = expP + 1;
    }
    var C = U128(u64_shl(mc.sig, 10u), vec2<u32>(0u, 0u));
    let diff = expP - mc.e;
    var expZ = expP;
    if (diff > 0) {
        C = u128_shr_jam(C, u32(min(diff, 128)));
    } else if (diff < 0) {
        P = u128_shr_jam(P, u32(min(-diff, 128)));
        expZ = mc.e;
    }
    var R: U128;
    var nz = np;
    if (np == nc) {
        R = u128_add(P, C);
        if ((R.hi.y & 0x80000000u) != 0u) {
            R = u128_shr_jam(R, 1u);
            expZ = expZ + 1;
        }
    } else {
        if (u128_eq(P, C)) { return vec2<u32>(0u, 0u); }
        if (u128_lt(C, P)) {
            nz = np;
            R = u128_sub(P, C);
        } else {
            nz = nc;
            R = u128_sub(C, P);
        }
        let clz = u128_clz(R);
        if (clz > 1u) {
            let sh = clz - 1u;
            R = u128_shl(R, sh);
            expZ = expZ - i32(sh);
        }
    }
    var fz = R.hi;
    if (!u64_zero(R.lo)) { fz.x = fz.x | 1u; }
    return f64_round_pack(nz, expZ - 1, fz);
}

/* Exact conversion from signed 32-bit integer to little-endian sf64. */
fn f64_from_i32(val: i32) -> vec2<u32> {
    if (val == 0) { return vec2<u32>(0u, 0u); }
    let neg = val < 0;
    let abs_val = select(u32(val), 0u - u32(val), neg);
    let msb_pos = 31u - countLeadingZeros(abs_val);
    let exp_raw = 1023u + msb_pos;
    let sig = u64_shl(vec2<u32>(abs_val, 0u), 52u - msb_pos);
    let hi = select(0u, 0x80000000u, neg) | (exp_raw << 20u) | (sig.y & 0x000FFFFFu);
    return vec2<u32>(sig.x, hi);
}

/* Round |x| < 2^30 to nearest integer (ties away from zero). */
fn f64_round_i32(x: vec2<u32>) -> i32 {
    let neg = f64_neg_bit(x);
    let shifted = f64_add(f64_abs(x), vec2<u32>(0x00000000u, 0x3FE00000u));
    let eb = f64_exp_bits(shifted);
    if (eb < 1023u) { return 0; }
    let e = eb - 1023u;
    if (e >= 30u) { return select(1073741823, -1073741823, neg); }
    var sig = f64_frac(shifted);
    sig.y = sig.y | 0x00100000u;
    let iv = u64_shr(sig, 52u - e).x;
    return select(i32(iv), -i32(iv), neg);
}

/* Scale a positive normal f64 by 2^n, handling overflow and subnormal outputs. */
fn f64_scale_pow2(x: vec2<u32>, n: i32) -> vec2<u32> {
    let e = i32(f64_exp_bits(x)) + n;
    if (e >= 2047) { return vec2<u32>(0u, 0x7FF00000u); }
    if (e >= 1) { return vec2<u32>(x.x, (u32(e) << 20u) | (x.y & 0x800FFFFFu)); }
    if (e < -54) { return vec2<u32>(0u, 0u); }
    var sig = f64_frac(x);
    sig.y = sig.y | 0x00100000u;
    return f64_round_pack(f64_neg_bit(x), e - 1, u64_shl(sig, 10u));
}

/* IEEE-754 correctly rounded square root (0 ULP):
 * normalized range reduction + 5 Newton-Raphson iterations + Tuckerman rounding. */
fn f64_sqrt(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }
    if (f64_is_zero(x)) { return x; }
    if (f64_neg_bit(x)) { return f64_qnan(); }
    if (f64_is_inf(x)) { return x; }

    let nx = f64_norm(x);
    let e_unbiased = nx.e - 1023;
    let k = e_unbiased >> 1u;
    let odd = (e_unbiased & 1) != 0;
    let m_exp = select(1023u, 1024u, odd);
    let m = vec2<u32>(nx.sig.x, (m_exp << 20u) | (nx.sig.y & 0x000FFFFFu));

    let SF64_HALF = vec2<u32>(0x00000000u, 0x3FE00000u);
    let SF64_ONE  = vec2<u32>(0x00000000u, 0x3FF00000u);
    let SF64_TWO  = vec2<u32>(0x00000000u, 0x40000000u);
    let SF64_QTR  = vec2<u32>(0x00000000u, 0x3FD00000u);
    var y = select(f64_fma(m, SF64_HALF, SF64_HALF), f64_fma(m, SF64_QTR, SF64_ONE), odd);

    for (var i = 0u; i < 5u; i = i + 1u) {
        y = f64_mul(f64_add(y, f64_div(m, y)), SF64_HALF);
    }

    /* Tuckerman exact rounding test: since m is an exact 53-bit float in [1, 4),
     * (y - 0.5 ulp)^2 > m iff y*(y - ulp) - m >= 0, and
     * (y + 0.5 ulp)^2 < m iff y*(y + ulp) - m < 0. */
    let neg_m = f64_neg(m);
    let zero = vec2<u32>(0u, 0u);
    if (u64_lt(SF64_ONE, y)) {
        let y_lo = u64_sub(y, vec2<u32>(1u, 0u));
        if (f64_ge(f64_fma(y, y_lo, neg_m), zero)) { y = y_lo; }
    }
    if (u64_lt(y, SF64_TWO)) {
        let y_hi = u64_add(y, vec2<u32>(1u, 0u));
        if (f64_lt(f64_fma(y, y_hi, neg_m), zero)) { y = y_hi; }
    }

    let out_exp = u32(i32(f64_exp_bits(y)) + k);
    return vec2<u32>(y.x, (out_exp << 20u) | (y.y & 0x000FFFFFu));
}

/* Shared 13-term Horner polynomial for exp(r) - 1 on |r| <= ln(2)/2. */
fn f64_expm1_poly(r: vec2<u32>) -> vec2<u32> {
    let c2  = vec2<u32>(0x00000000u, 0x3FE00000u); /* 1/2!  */
    let c3  = vec2<u32>(0x55555555u, 0x3FC55555u); /* 1/3!  */
    let c4  = vec2<u32>(0x55555555u, 0x3FA55555u); /* 1/4!  */
    let c5  = vec2<u32>(0x11111111u, 0x3F811111u); /* 1/5!  */
    let c6  = vec2<u32>(0x16C16C17u, 0x3F56C16Cu); /* 1/6!  */
    let c7  = vec2<u32>(0x1A01A01Au, 0x3F2A01A0u); /* 1/7!  */
    let c8  = vec2<u32>(0x1A01A01Au, 0x3EFA01A0u); /* 1/8!  */
    let c9  = vec2<u32>(0xA556C734u, 0x3EC71DE3u); /* 1/9!  */
    let c10 = vec2<u32>(0xB7789F5Cu, 0x3E927E4Fu); /* 1/10! */
    let c11 = vec2<u32>(0x67F544E4u, 0x3E5AE645u); /* 1/11! */
    let c12 = vec2<u32>(0xEFF8D898u, 0x3E21EED8u); /* 1/12! */
    let c13 = vec2<u32>(0x13A86D09u, 0x3DE61246u); /* 1/13! */
    var p = c13;
    p = f64_fma(p, r, c12);
    p = f64_fma(p, r, c11);
    p = f64_fma(p, r, c10);
    p = f64_fma(p, r, c9);
    p = f64_fma(p, r, c8);
    p = f64_fma(p, r, c7);
    p = f64_fma(p, r, c6);
    p = f64_fma(p, r, c5);
    p = f64_fma(p, r, c4);
    p = f64_fma(p, r, c3);
    p = f64_fma(p, r, c2);
    return f64_fma(r, f64_mul(r, p), r);
}

/* Natural exponential e^x: Cody-Waite ln2 reduction + 13-term Horner via f64_fma. */
fn f64_exp(x: vec2<u32>) -> vec2<u32> {
    let SF64_ONE = vec2<u32>(0x00000000u, 0x3FF00000u);
    if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }
    if (f64_is_zero(x)) { return SF64_ONE; }
    let max_val = vec2<u32>(0xFEFA39EFu, 0x40862E42u); /*  709.782712893384  */
    let min_val = vec2<u32>(0xD52D3052u, 0xC0874910u); /* -745.1332191019412 */
    if (f64_gt(x, max_val)) { return vec2<u32>(0u, 0x7FF00000u); }
    if (f64_lt(x, min_val)) { return vec2<u32>(0u, 0u); }

    let inv_ln2 = vec2<u32>(0x652B82FEu, 0x3FF71547u);
    let ln2_hi  = vec2<u32>(0xFEFA39EFu, 0x3FE62E42u);
    let ln2_lo  = vec2<u32>(0x3B39803Fu, 0x3C7ABC9Eu);
    let n_int = f64_round_i32(f64_mul(x, inv_ln2));
    let neg_n = f64_from_i32(-n_int);
    var r = f64_fma(neg_n, ln2_hi, x);
    r = f64_fma(neg_n, ln2_lo, r);

    let exp_r = f64_add(SF64_ONE, f64_expm1_poly(r));
    if (n_int == 0) { return exp_r; }
    return f64_scale_pow2(exp_r, n_int);
}

/* Natural logarithm ln(x): [sqrt(2)/2, sqrt(2)] reduction + odd-power poly via f64_fma. */
fn f64_log(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }
    if (f64_is_zero(x)) { return vec2<u32>(0u, 0xFFF00000u); }
    if (f64_neg_bit(x)) { return f64_qnan(); }
    if (f64_is_inf(x)) { return vec2<u32>(0u, 0x7FF00000u); }

    let SF64_HALF  = vec2<u32>(0x00000000u, 0x3FE00000u);
    let SF64_ONE   = vec2<u32>(0x00000000u, 0x3FF00000u);
    let SF64_TWO   = vec2<u32>(0x00000000u, 0x40000000u);
    let SF64_SQRT2 = vec2<u32>(0x667F3BCDu, 0x3FF6A09Eu);
    let ln2_hi     = vec2<u32>(0xFEFA39EFu, 0x3FE62E42u);
    let ln2_lo     = vec2<u32>(0x3B39803Fu, 0x3C7ABC9Eu);

    let nx = f64_norm(x);
    var n = nx.e - 1023;
    var f = vec2<u32>(nx.sig.x, 0x3FF00000u | (nx.sig.y & 0x000FFFFFu));
    if (f64_gt(f, SF64_SQRT2)) {
        f = f64_mul(f, SF64_HALF);
        n = n + 1;
    }

    let s = f64_div(f64_sub(f, SF64_ONE), f64_add(f, SF64_ONE));
    let s2 = f64_mul(s, s);
    let c1  = vec2<u32>(0x55555555u, 0x3FE55555u); /* 2/3  */
    let c2  = vec2<u32>(0x9999999Au, 0x3FD99999u); /* 2/5  */
    let c3  = vec2<u32>(0x92492492u, 0x3FD24924u); /* 2/7  */
    let c4  = vec2<u32>(0x1C71C71Cu, 0x3FCC71C7u); /* 2/9  */
    let c5  = vec2<u32>(0x745D1746u, 0x3FC745D1u); /* 2/11 */
    let c6  = vec2<u32>(0x13B13B14u, 0x3FC3B13Bu); /* 2/13 */
    let c7  = vec2<u32>(0x11111111u, 0x3FC11111u); /* 2/15 */
    let c8  = vec2<u32>(0x1E1E1E1Eu, 0x3FBE1E1Eu); /* 2/17 */
    let c9  = vec2<u32>(0xBCA1AF28u, 0x3FBAF286u); /* 2/19 */
    let c10 = vec2<u32>(0x18618618u, 0x3FB86186u); /* 2/21 */

    var p = c10;
    p = f64_fma(p, s2, c9);
    p = f64_fma(p, s2, c8);
    p = f64_fma(p, s2, c7);
    p = f64_fma(p, s2, c6);
    p = f64_fma(p, s2, c5);
    p = f64_fma(p, s2, c4);
    p = f64_fma(p, s2, c3);
    p = f64_fma(p, s2, c2);
    p = f64_fma(p, s2, c1);
    let log_f = f64_fma(s, f64_mul(s2, p), f64_mul(SF64_TWO, s));
    if (n == 0) { return log_f; }
    let n_sf = f64_from_i32(n);
    return f64_fma(n_sf, ln2_hi, f64_fma(n_sf, ln2_lo, log_f));
}

/* 1248-bit (39x32-bit fractional + 1 leading zero word) table of 2/pi for
 * exact Payne-Hanek range reduction across the entire IEEE-754 binary64 range. */
var<private> SF64_TWO_OVER_PI_W: array<u32, 40> = array<u32, 40>(
    0x00000000u, 0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u,
    0xF534DDC0u, 0xDB629599u, 0x3C439041u, 0xFE5163ABu,
    0xDEBBC561u, 0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu,
    0x09D1921Cu, 0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u,
    0x2EBB4484u, 0xE99C7026u, 0xB45F7E41u, 0x3991D639u,
    0x835339F4u, 0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu,
    0xDE05980Fu, 0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu,
    0x27CB09B7u, 0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u,
    0xEBE5F17Bu, 0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u,
    0x1F8D5D08u, 0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u
);

/* Trigonometric range reduction to [-pi/4, pi/4] + quadrant (0..3).
 * Uses 3-term Cody-Waite for |x| < 2^27 and exact 192-bit Payne-Hanek
 * multi-word 2/pi reduction for |x| >= 2^27 (<= 1 ULP up to Number.MAX_VALUE). */
struct Sf64TrigRed { r: vec2<u32>, q: u32 };

fn f64_trig_reduce_payne_hanek(x: vec2<u32>) -> Sf64TrigRed {
    let neg = f64_neg_bit(x);
    let e = i32(f64_exp_bits(x)) - 1023;
    let m_lo = x.x;
    let m_hi = (x.y & 0xFFFFFu) | 0x100000u;
    let p = e - 52;
    let s = u32(p + 30);
    let w0 = s >> 5u;
    let sh = s & 31u;

    var c: array<u32, 6>;
    if (sh == 0u) {
        for (var i: u32 = 0u; i < 6u; i = i + 1u) {
            c[i] = SF64_TWO_OVER_PI_W[w0 + i];
        }
    } else {
        let rsh = 32u - sh;
        for (var i: u32 = 0u; i < 6u; i = i + 1u) {
            c[i] = (SF64_TWO_OVER_PI_W[w0 + i] << sh) | (SF64_TWO_OVER_PI_W[w0 + i + 1u] >> rsh);
        }
    }

    /* Exact 53x192 -> 192-bit multiply mod 2^192 (bits >= 192 are multiples of 4) */
    var prod: array<u32, 6>;
    var carry: u32 = 0u;
    for (var idx: i32 = 5; idx >= 0; idx = idx - 1) {
        let i = u32(idx);
        let m = mul32(c[i], m_lo);
        let lo = m.x + carry;
        let c_lo = select(0u, 1u, lo < m.x);
        prod[i] = lo;
        carry = m.y + c_lo;
    }
    carry = 0u;
    for (var idx: i32 = 4; idx >= 0; idx = idx - 1) {
        let i = u32(idx);
        let m = mul32(c[i + 1u], m_hi);
        let s1 = prod[i] + m.x;
        let c1 = select(0u, 1u, s1 < prod[i]);
        let s2 = s1 + carry;
        let c2 = select(0u, 1u, s2 < s1);
        prod[i] = s2;
        carry = m.y + c1 + c2;
    }

    var q = prod[0] >> 30u;
    var frac_neg = false;
    if ((prod[0] & 0x20000000u) != 0u) {
        q = (q + 1u) & 3u;
        frac_neg = true;
        var ncarry: u32 = 1u;
        for (var idx: i32 = 5; idx >= 1; idx = idx - 1) {
            let i = u32(idx);
            let inv = ~prod[i];
            let sm = inv + ncarry;
            ncarry = select(0u, 1u, sm < inv);
            prod[i] = sm;
        }
        prod[0] = ((~prod[0]) + ncarry) & 0x3FFFFFFFu;
    } else {
        prod[0] = prod[0] & 0x3FFFFFFFu;
    }

    var nz: u32 = 6u;
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        if (prod[i] != 0u) {
            nz = i;
            break;
        }
    }
    let r_neg = (neg != frac_neg);
    let q_final = select(q, (4u - q) & 3u, neg);
    if (nz == 6u) {
        return Sf64TrigRed(f64_signed(r_neg, 0u), q_final);
    }

    let w_nz = prod[nz];
    let w_nz1 = select(0u, prod[nz + 1u], nz + 1u < 6u);
    let w_nz2 = select(0u, prod[nz + 2u], nz + 2u < 6u);
    let lz = countLeadingZeros(w_nz);
    let lead = 32u * nz + lz;
    var h0 = w_nz;
    var h1 = w_nz1;
    if (lz != 0u) {
        let rlz = 32u - lz;
        h0 = (w_nz << lz) | (w_nz1 >> rlz);
        h1 = (w_nz1 << lz) | (w_nz2 >> rlz);
    }
    let f_sig = vec2<u32>(h1, h0);
    /* Multiply 64-bit normalized |frac| by 64-bit rounded (pi/2) * 2^63 */
    let PIO2_U64 = vec2<u32>(0x2168C235u, 0xC90FDAA2u);
    let full = mul64(f_sig, PIO2_U64);
    let lo_nz = (full.lo.x | full.lo.y) != 0u;
    var sig62: vec2<u32>;
    var exp_in: i32;
    if ((full.hi.y & 0x80000000u) != 0u) {
        let sticky = select(0u, 1u, lo_nz || ((full.hi.x & 1u) != 0u));
        let shifted = u64_shr(full.hi, 1u);
        sig62 = vec2<u32>(shifted.x | sticky, shifted.y);
        exp_in = 1024 - i32(lead);
    } else {
        let sticky = select(0u, 1u, lo_nz);
        sig62 = vec2<u32>(full.hi.x | sticky, full.hi.y);
        exp_in = 1023 - i32(lead);
    }
    return Sf64TrigRed(f64_round_pack(r_neg, exp_in, sig62), q_final);
}

fn f64_trig_reduce(x: vec2<u32>) -> Sf64TrigRed {
    if (f64_exp_bits(x) >= 1050u) {
        return f64_trig_reduce_payne_hanek(x);
    }
    let two_over_pi = vec2<u32>(0x6DC9C883u, 0x3FE45F30u);
    let pio2_1 = vec2<u32>(0x54442D18u, 0x3FF921FBu);
    let pio2_2 = vec2<u32>(0x33145C07u, 0x3C91A626u);
    let pio2_3 = vec2<u32>(0xB7ED8FBCu, 0xB91F1976u);

    let k = f64_round_i32(f64_mul(x, two_over_pi));
    let neg_k = f64_from_i32(-k);
    var r = f64_fma(neg_k, pio2_1, x);
    r = f64_fma(neg_k, pio2_2, r);
    r = f64_fma(neg_k, pio2_3, r);
    return Sf64TrigRed(r, u32(k & 3));
}

fn f64_sin_poly(r: vec2<u32>) -> vec2<u32> {
    let r2 = f64_mul(r, r);
    let s3  = vec2<u32>(0x55555555u, 0xBFC55555u);
    let s5  = vec2<u32>(0x11111111u, 0x3F811111u);
    let s7  = vec2<u32>(0x1A01A01Au, 0xBF2A01A0u);
    let s9  = vec2<u32>(0xA556C734u, 0x3EC71DE3u);
    let s11 = vec2<u32>(0x67F544E4u, 0xBE5AE645u);
    let s13 = vec2<u32>(0x13A86D09u, 0x3DE61246u);
    let s15 = vec2<u32>(0xE733B81Fu, 0xBD6AE7F3u);
    let s17 = vec2<u32>(0x7030AD4Au, 0x3CE952C7u);
    var p = s17;
    p = f64_fma(p, r2, s15);
    p = f64_fma(p, r2, s13);
    p = f64_fma(p, r2, s11);
    p = f64_fma(p, r2, s9);
    p = f64_fma(p, r2, s7);
    p = f64_fma(p, r2, s5);
    p = f64_fma(p, r2, s3);
    return f64_fma(r, f64_mul(r2, p), r);
}

fn f64_cos_poly(r: vec2<u32>) -> vec2<u32> {
    let SF64_ONE = vec2<u32>(0x00000000u, 0x3FF00000u);
    let r2 = f64_mul(r, r);
    let c2  = vec2<u32>(0x00000000u, 0xBFE00000u);
    let c4  = vec2<u32>(0x55555555u, 0x3FA55555u);
    let c6  = vec2<u32>(0x16C16C17u, 0xBF56C16Cu);
    let c8  = vec2<u32>(0x1A01A01Au, 0x3EFA01A0u);
    let c10 = vec2<u32>(0xB7789F5Cu, 0xBE927E4Fu);
    let c12 = vec2<u32>(0xEFF8D898u, 0x3E21EED8u);
    let c14 = vec2<u32>(0xA8C07C9Du, 0xBDA93974u);
    let c16 = vec2<u32>(0xE733B81Fu, 0x3D2AE7F3u);
    var p = c16;
    p = f64_fma(p, r2, c14);
    p = f64_fma(p, r2, c12);
    p = f64_fma(p, r2, c10);
    p = f64_fma(p, r2, c8);
    p = f64_fma(p, r2, c6);
    p = f64_fma(p, r2, c4);
    p = f64_fma(p, r2, c2);
    return f64_fma(r2, p, SF64_ONE);
}

fn f64_sin(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x) || f64_is_inf(x)) { return f64_qnan(); }
    if (f64_is_zero(x)) { return x; }
    let red = f64_trig_reduce(x);
    switch (red.q) {
        case 0u: { return f64_sin_poly(red.r); }
        case 1u: { return f64_cos_poly(red.r); }
        case 2u: { return f64_neg(f64_sin_poly(red.r)); }
        default: { return f64_neg(f64_cos_poly(red.r)); }
    }
}

fn f64_cos(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x) || f64_is_inf(x)) { return f64_qnan(); }
    if (f64_is_zero(x)) { return vec2<u32>(0u, 0x3FF00000u); }
    let red = f64_trig_reduce(x);
    switch (red.q) {
        case 0u: { return f64_cos_poly(red.r); }
        case 1u: { return f64_neg(f64_sin_poly(red.r)); }
        case 2u: { return f64_neg(f64_cos_poly(red.r)); }
        default: { return f64_sin_poly(red.r); }
    }
}

/* Hyperbolic tangent: |x| >= 20 saturation, odd symmetry,
 * small-|x| cancellation-free expm1 branch, (e^(2|x|)-1)/(e^(2|x|)+1). */
fn f64_tanh(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }
    if (f64_is_zero(x)) { return x; }
    let neg = f64_neg_bit(x);
    let ax = f64_abs(x);
    let SF64_ONE = vec2<u32>(0x00000000u, 0x3FF00000u);
    let SF64_TWO = vec2<u32>(0x00000000u, 0x40000000u);
    let SF64_TWENTY = vec2<u32>(0x00000000u, 0x40340000u);
    if (f64_ge(ax, SF64_TWENTY)) {
        return select(SF64_ONE, vec2<u32>(0u, 0xBFF00000u), neg);
    }
    let small_thresh = vec2<u32>(0x00000000u, 0x3FC60000u); /* 0.171875 < ln(2)/4 */
    var res: vec2<u32>;
    if (f64_lt(ax, small_thresh)) {
        let t = f64_expm1_poly(f64_mul(SF64_TWO, ax));
        res = f64_div(t, f64_add(t, SF64_TWO));
    } else {
        let e2x = f64_exp(f64_mul(SF64_TWO, ax));
        res = f64_div(f64_sub(e2x, SF64_ONE), f64_add(e2x, SF64_ONE));
    }
    return select(res, f64_neg(res), neg);
}

/* Logistic sigmoid 1 / (1 + exp(-x)) with overflow-free branch for x < 0 vs x >= 0. */
fn f64_sigmoid(x: vec2<u32>) -> vec2<u32> {
    if (f64_is_nan(x)) { return vec2<u32>(x.x, x.y | 0x80000u); }
    let SF64_ONE = vec2<u32>(0x00000000u, 0x3FF00000u);
    if (f64_neg_bit(x) && !f64_is_zero(x)) {
        let ex = f64_exp(x);
        return f64_div(ex, f64_add(SF64_ONE, ex));
    }
    let enx = f64_exp(f64_neg(x));
    return f64_div(SF64_ONE, f64_add(SF64_ONE, enx));
}
`;

    /* GEMM. Accumulation is in the same k order as the CPU triple loop
     * (lib/backend/gpu/gpu_memory_stub.cpp), with one rounding per multiply
     * and per add, so the sf64 result is bit-identical to the CPU path. */
    const WGSL_GEMM_F32 = `
struct Dims {
    M: u32, K: u32, N: u32, pad: u32,
    base_x: u32, base_y: u32, pad2: u32, pad3: u32
};
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;

@compute @workgroup_size(${GEMM_TILE}, ${GEMM_TILE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y + d.base_y;
    let col = gid.x + d.base_x;
    if (row >= d.M || col >= d.N) { return; }
    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < d.K; k = k + 1u) {
        acc = acc + A[row * d.K + k] * B[k * d.N + col];
    }
    C[row * d.N + col] = acc;
}
`;

    const WGSL_GEMM_SF64 = `
struct Dims {
    M: u32, K: u32, N: u32, pad: u32,
    base_x: u32, base_y: u32, pad2: u32, pad3: u32
};
@group(0) @binding(0) var<storage, read> A: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> B: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> C: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> d: Dims;
${WGSL_SF64}
@compute @workgroup_size(${GEMM_TILE}, ${GEMM_TILE}, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y + d.base_y;
    let col = gid.x + d.base_x;
    if (row >= d.M || col >= d.N) { return; }
    var acc = vec2<u32>(0u, 0u);
    for (var k: u32 = 0u; k < d.K; k = k + 1u) {
        acc = f64_add(acc, f64_mul(A[row * d.K + k], B[k * d.N + col]));
    }
    C[row * d.N + col] = acc;
}
`;

    /* Elementwise. Op numbering is EshkolElementwiseOp verbatim. Unary ops
     * ignore B. Missing-B identity handling matches the stub backend:
     * 0 for add/sub, 1 for mul/div -- the host side supplies that operand. */
    const WGSL_ELEM_F32 = `
struct Params { n: u32, op: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> B: array<f32>;
@group(0) @binding(2) var<storage, read_write> OUT: array<f32>;
@group(0) @binding(3) var<uniform> p: Params;

@compute @workgroup_size(${ELEM_WORKGROUP}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let a = A[i];
    let b = B[i];
    var r: f32 = 0.0;
    switch (p.op) {
        case 0u:  { r = a + b; }
        case 1u:  { r = a - b; }
        case 2u:  { r = a * b; }
        case 3u:  { r = a / b; }
        case 4u:  { r = -a; }
        case 5u:  { r = abs(a); }
        case 6u:  { r = exp(a); }
        case 7u:  { r = log(a); }
        case 8u:  { r = sin(a); }
        case 9u:  { r = cos(a); }
        case 10u: { r = tanh(a); }
        case 11u: { r = max(a, 0.0); }
        case 12u: { r = 1.0 / (1.0 + exp(-a)); }
        case 13u: { r = sqrt(a); }
        case 14u: { r = 1.0 / a; }
        default:  { r = 0.0; }
    }
    OUT[i] = r;
}
`;

    /* sf64 elementwise covers all 15 EshkolElementwiseOp operations:
     * correctly-rounded IEEE arithmetic (add/sub/mul/div/neg/abs/relu/sqrt/reciprocal)
     * plus full-precision f64 transcendentals (exp/log/sin/cos/tanh/sigmoid). */
    const SF64_ELEM_OPS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
    const WGSL_ELEM_SF64 = `
struct Params { n: u32, op: u32, pad0: u32, pad1: u32 };
@group(0) @binding(0) var<storage, read> A: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read> B: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> OUT: array<vec2<u32>>;
@group(0) @binding(3) var<uniform> p: Params;
${WGSL_SF64}
@compute @workgroup_size(${ELEM_WORKGROUP}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= p.n) { return; }
    let a = A[i];
    let b = B[i];
    var r = vec2<u32>(0u, 0u);
    switch (p.op) {
        case 0u:  { r = f64_add(a, b); }
        case 1u:  { r = f64_add(a, f64_neg(b)); }
        case 2u:  { r = f64_mul(a, b); }
        case 3u:  { r = f64_div(a, b); }
        case 4u:  { r = f64_neg(a); }
        case 5u:  { r = f64_abs(a); }
        case 6u:  { r = f64_exp(a); }
        case 7u:  { r = f64_log(a); }
        case 8u:  { r = f64_sin(a); }
        case 9u:  { r = f64_cos(a); }
        case 10u: { r = f64_tanh(a); }
        case 11u: { if (f64_lt(vec2<u32>(0u, 0u), a)) { r = a; } else { r = vec2<u32>(0u, 0u); } }
        case 12u: { r = f64_sigmoid(a); }
        case 13u: { r = f64_sqrt(a); }
        case 14u: { r = f64_div(vec2<u32>(0u, 0x3FF00000u), a); }
        default:  { r = f64_qnan(); }
    }
    OUT[i] = r;
}
`;

    /* Reduction. Each invocation folds one contiguous block in index order;
     * the host folds the block partials in block order in f64. MIN/MAX use
     * the same strict comparison as the CPU loop, so ties and NaN behave
     * identically; SUM/PROD/MEAN are reassociated at block boundaries only. */
    const WGSL_REDUCE_SF64 = `
struct Params { n: u32, op: u32, per_block: u32, blocks: u32 };
@group(0) @binding(0) var<storage, read> IN: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> OUT: array<vec2<u32>>;
@group(0) @binding(2) var<uniform> p: Params;
${WGSL_SF64}
@compute @workgroup_size(${REDUCE_WORKGROUP}, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let block = gid.x;
    if (block >= p.blocks) { return; }
    let start = block * p.per_block;
    let end = min(start + p.per_block, p.n);
    var acc = vec2<u32>(0u, 0u);
    if (p.op == 1u) { acc = vec2<u32>(0u, 0x3FF00000u); }
    if (p.op == 2u) { acc = vec2<u32>(0u, 0x7FF00000u); }
    if (p.op == 3u) { acc = vec2<u32>(0u, 0xFFF00000u); }
    for (var i = start; i < end; i = i + 1u) {
        let v = IN[i];
        switch (p.op) {
            case 1u: { acc = f64_mul(acc, v); }
            case 2u: { if (f64_lt(v, acc)) { acc = v; } }
            case 3u: { if (f64_lt(acc, v)) { acc = v; } }
            default: { acc = f64_add(acc, v); }
        }
    }
    OUT[block] = acc;
}
`;

    /* ===================== helpers ===================== */

    function encodeF32(src, count) {
        const out = new Float32Array(count);
        for (let i = 0; i < count; i++) out[i] = src[i];
        return out;
    }

    /* The sf64 kernels consume f64 bit patterns directly: copy the operand
     * bytes out of wasm memory (writeBuffer needs a stable source). */
    function f64Bytes(src) {
        return new Float64Array(src);
    }

    /* ===================== backend ===================== */

    class EshkolWebGPU {
        constructor(device, opts) {
            const o = opts || {};
            this.device = device;
            this.threshold = (typeof o.threshold === 'number' && o.threshold > 0)
                ? o.threshold : DEFAULT_THRESHOLD;
            const deviceLimit = device && device.limits &&
                Number(device.limits.maxComputeWorkgroupsPerDimension);
            this.maxComputeWorkgroupsPerDimension = Number.isSafeInteger(deviceLimit) &&
                deviceLimit > 0 ? deviceLimit : 65535;
            /* Same default as the native backends (ESHKOL_GPU_PRECISION). */
            const requestedPrecision = o.precision === undefined ? 'exact' : o.precision;
            this.precision = requestedPrecision;
            this.precisionKnown = PRECISION_TIERS.has(requestedPrecision);
            this.gateTolerance = (typeof o.gateTolerance === 'number' &&
                                  Number.isFinite(o.gateTolerance) &&
                                  o.gateTolerance > 0) ? o.gateTolerance : GPU_GATE_TOL;
            this.pipelines = new Map();
            /* Non-vacuity telemetry: a differential gate asserts these move. */
            this.dispatchCount = 0;
            this.fallbackCount = 0;
            this.executionMarker = 0;
            this.lastExecutionMarker = 0;
            this.dispatchHistory = [];
            this.lastPath = 'none';
            this.memory = null;
            this.log = o.log || function () {};
            this.diagnostics = [];
            const precisionReason = this.gpuPrecisionReason();
            if (precisionReason) {
                this.diagnostics.push(precisionReason);
                this.log('[WebGPU] ' + this.diagnostics[this.diagnostics.length - 1]);
            } else if (this.precision === 'fast') {
                const optIn = 'explicit reduced-precision opt-in: fast tier, ' +
                    'gate tolerance=' + this.gateTolerance;
                this.diagnostics.push(optIn);
                this.log('[WebGPU] ' + optIn);
            }
        }

        /* Async device acquisition. Done once, before the wasm module is
         * instantiated, so eshkol_gpu_init() on the C side is a synchronous
         * query of an already-resolved device -- no suspension at init. */
        static async create(opts) {
            const o = opts || {};
            if (typeof navigator === 'undefined' || !navigator.gpu) {
                return { ok: false, reason: 'navigator.gpu unavailable (no WebGPU in this browser)' };
            }
            let adapter;
            try {
                adapter = await navigator.gpu.requestAdapter(
                    o.adapterOptions || { powerPreference: 'high-performance' });
            } catch (e) {
                return { ok: false, reason: 'requestAdapter threw: ' + e };
            }
            if (!adapter) return { ok: false, reason: 'no WebGPU adapter (headless without a GPU?)' };
            let device;
            try {
                device = await adapter.requestDevice();
            } catch (e) {
                return { ok: false, reason: 'requestDevice threw: ' + e };
            }
            if (!device) return { ok: false, reason: 'requestDevice returned null' };

            const be = new EshkolWebGPU(device, o);
            if (!be.precisionKnown) {
                return { ok: false, unsupported: true, reason: be.diagnostics[0] };
            }
            device.lost.then((info) => {
                be.diagnostics.push('device lost: ' + info.message);
                be.device = null;
            });
            be.log('[WebGPU] backend active, precision tier=' + be.precision +
                   (be.precision === 'fast' ? ' (f32)' : ' (sf64, IEEE f64)') +
                   ', threshold=' + be.threshold);
            return { ok: true, backend: be, adapter: adapter };
        }

        /* ---- the dispatch predicate, same shape as the native backends ---- */

        getBackend() { return this.device ? ESHKOL_GPU_WEBGPU : ESHKOL_GPU_NONE; }
        backendName() { return this.device ? 'WebGPU (browser compute)' : 'CPU only'; }
        setThreshold(t) { if (t > 0) this.threshold = t; }
        getThreshold() { return this.threshold; }

        /* `exact` and `high` are both served by the sf64 kernels (IEEE f64,
         * correctly rounded), which meets either contract. `fast` is f32 and
         * is admitted only under an explicit tolerance no tighter than the
         * f32 floor. */
        _f64Tier() { return this.precision === 'exact' || this.precision === 'high'; }

        gpuPrecisionReason() {
            if (!this.precisionKnown) {
                return 'UNSUPPORTED: unknown WebGPU precision tier ' + String(this.precision);
            }
            if (this.precision === 'fast' &&
                !(Number.isFinite(this.gateTolerance) && this.gateTolerance >= FAST_GATE_TOL)) {
                return 'UNSUPPORTED: WebGPU precision tier fast requires gateTolerance >= ' +
                    FAST_GATE_TOL;
            }
            return null;
        }

        fastAdmitted() {
            return this.precision === 'fast' && this.gpuPrecisionReason() === null;
        }

        _tierAdmitted() {
            if (!this.device || this.gpuPrecisionReason()) return false;
            return this._f64Tier() || this.fastAdmitted();
        }

        /* Mirrors eshkol_gpu_should_use(): active backend AND at or above the
         * element-count threshold. */
        shouldUse(numElements) {
            return this._tierAdmitted() && numElements >= this.threshold;
        }

        supportsOperation(kind, op) {
            if (!this._tierAdmitted()) return false;
            if (kind === 'matmul') return true;
            if (kind === 'elementwise') {
                return this._f64Tier() ? SF64_ELEM_OPS.includes(Number(op))
                                       : (Number(op) >= 0 && Number(op) <= ELEM.RECIPROCAL);
            }
            if (kind === 'reduce') {
                /* The reduction kernel is sf64 only; an f32 reduction would
                 * lose far more than an f32 elementwise op. */
                return this._f64Tier() &&
                    [REDUCE.SUM, REDUCE.PROD, REDUCE.MIN, REDUCE.MAX, REDUCE.MEAN]
                        .includes(Number(op));
            }
            return false;
        }

        supportsF64() { return false; }   /* no native hardware f64 in WGSL */
        /* Any correct f64 path, native or emulated -- same meaning as
         * eshkol_gpu_has_fp64() on Metal, whose f64 is also soft-float. */
        hasFp64() { return !!this.device && this.precisionKnown && this._f64Tier(); }

        setMemory(mem) { this.memory = mem; }

        _f64View(ptr, count, memory) {
            const mem = memory === undefined ? this.memory : memory;
            return new Float64Array(mem.buffer, ptr, count);
        }

        _pipeline(key, wgsl) {
            let p = this.pipelines.get(key);
            if (!p) {
                const mod = this.device.createShaderModule({ code: wgsl });
                p = this.device.createComputePipeline({
                    layout: 'auto',
                    compute: { module: mod, entryPoint: 'main' }
                });
                this.pipelines.set(key, p);
            }
            return p;
        }

        _storage(data) {
            const buf = this.device.createBuffer({
                size: Math.max(data.byteLength, 4),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC
            });
            this.device.queue.writeBuffer(buf, 0, data);
            return buf;
        }

        _outStorage(bytes) {
            return this.device.createBuffer({
                size: Math.max(bytes, 4),
                usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC
            });
        }

        _uniform(u32s) {
            const buf = this.device.createBuffer({
                size: Math.max(16, u32s.length * 4),
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
            });
            this.device.queue.writeBuffer(buf, 0, new Uint32Array(u32s));
            return buf;
        }

        _recordExecution(path) {
            const marker = ++this.executionMarker;
            this.lastExecutionMarker = marker;
            this.dispatchCount++;
            this.lastPath = path;
            /* A result token belongs to this dispatch. Backend-wide counters
             * remain telemetry only and must not be used to identify an
             * overlapping call's completion. */
            return { marker, path };
        }

        _destroyBuffers(...buffers) {
            for (const buffer of buffers) if (buffer) buffer.destroy();
        }

        async _submitDispatch(encoder, pass, x, y, z, label, afterPass) {
            let scopeOpen = true;
            this.device.pushErrorScope('validation');
            try {
                pass.dispatchWorkgroups(x, y, z);
                pass.end();
                if (afterPass) afterPass();
                this.device.queue.submit([encoder.finish()]);
                const error = await this.device.popErrorScope();
                scopeOpen = false;
                if (error) {
                    const detail = error.message || String(error);
                    const failure = new Error('WebGPU validation error during ' + label + ': ' + detail);
                    failure.webgpuValidation = true;
                    throw failure;
                }
                this.dispatchHistory.push({ x, y, z, label });
            } catch (e) {
                if (scopeOpen) {
                    try { await this.device.popErrorScope(); } catch (_) {}
                }
                throw e;
            }
        }

        /* The single async boundary. Everything above is synchronous JS;
         * only the readback suspends, and JSPI carries the wasm stack across
         * exactly this await. */
        async _readback(gpuBuf, bytes) {
            let read = null;
            let mapped = false;
            try {
                read = this.device.createBuffer({
                    size: bytes,
                    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ
                });
                const enc = this.device.createCommandEncoder();
                enc.copyBufferToBuffer(gpuBuf, 0, read, 0, bytes);
                this.device.queue.submit([enc.finish()]);
                await read.mapAsync(GPUMapMode.READ);
                mapped = true;
                return read.getMappedRange().slice(0);
            } finally {
                if (read) {
                    if (mapped) read.unmap();
                    read.destroy();
                }
            }
        }

        /* Operand upload: sf64 kernels take the f64 bit patterns verbatim;
         * the fast tier converts to f32. */
        _encode(ptr, count, memory) {
            const v = this._f64View(ptr, count, memory);
            return this._f64Tier() ? f64Bytes(v) : encodeF32(v, count);
        }

        _decode(raw, ptr, count, memory) {
            const dst = this._f64View(ptr, count, memory);
            if (this._f64Tier()) dst.set(new Float64Array(raw, 0, count));
            else { const f = new Float32Array(raw); for (let i = 0; i < count; i++) dst[i] = f[i]; }
        }

        /* ---------------- GEMM ---------------- */

        /* C = A * B, all row-major, pointers are byte offsets into wasm memory
         * holding f64. Mirrors eshkol_gpu_matmul_f64 / eshkol_matmul_dispatch. */
        async matmulF64(aPtr, bPtr, cPtr, M, K, N, memory = this.memory) {
            if (!this.supportsOperation('matmul')) {
                throw new Error('UNSUPPORTED: WebGPU matmul is not admitted for precision tier ' + this.precision);
            }
            const sf = this._f64Tier();
            const encA = this._encode(aPtr, M * K, memory);
            const encB = this._encode(bPtr, K * N, memory);
            const outBytes = M * N * (sf ? 8 : 4);

            let bufA = null, bufB = null, bufC = null;
            const dims = [];
            try {
                bufA = this._storage(encA);
                bufB = this._storage(encB);
                bufC = this._outStorage(outBytes);

                const pipe = this._pipeline(sf ? 'gemm_sf64' : 'gemm_f32',
                                            sf ? WGSL_GEMM_SF64 : WGSL_GEMM_F32);
                const layout = pipe.getBindGroupLayout(0);
                const groupsX = Math.ceil(N / GEMM_TILE);
                const groupsY = Math.ceil(M / GEMM_TILE);
                const limit = this.maxComputeWorkgroupsPerDimension;
                for (let baseY = 0; baseY < groupsY; baseY += limit) {
                    const y = Math.min(limit, groupsY - baseY);
                    for (let baseX = 0; baseX < groupsX; baseX += limit) {
                        const x = Math.min(limit, groupsX - baseX);
                        const tileDims = this._uniform([
                            M, K, N, 0, baseX * GEMM_TILE, baseY * GEMM_TILE, 0, 0
                        ]);
                        dims.push(tileDims);
                        const bg = this.device.createBindGroup({
                            layout,
                            entries: [
                                { binding: 0, resource: { buffer: bufA } },
                                { binding: 1, resource: { buffer: bufB } },
                                { binding: 2, resource: { buffer: bufC } },
                                { binding: 3, resource: { buffer: tileDims } }
                            ]
                        });
                        const enc = this.device.createCommandEncoder();
                        const pass = enc.beginComputePass();
                        pass.setPipeline(pipe);
                        pass.setBindGroup(0, bg);
                        await this._submitDispatch(enc, pass, x, y, 1,
                            'gemm ' + x + 'x' + y + ' workgroups');
                    }
                }

                const raw = await this._readback(bufC, outBytes);
                this._decode(raw, cPtr, M * N, memory);
                return this._recordExecution(sf ? 'webgpu:gemm_sf64' : 'webgpu:gemm_f32');
            } finally {
                this._destroyBuffers(bufA, bufB, bufC, ...dims);
            }
        }

        /* ---------------- elementwise ---------------- */

        async elementwiseF64(aPtr, bPtr, outPtr, n, op, memory = this.memory) {
            if (!this.supportsOperation('elementwise', op)) {
                throw new Error('UNSUPPORTED: WebGPU elementwise op ' + op +
                                ' has no kernel for precision tier ' + this.precision);
            }
            const sf = this._f64Tier();
            const encA = this._encode(aPtr, n, memory);

            /* Binary ops read B; unary ops get the identity operand the stub
             * backend uses so the kernel needs no separate unary variant. */
            let encB;
            if (bPtr !== 0 && op <= ELEM.DIV) {
                encB = this._encode(bPtr, n, memory);
            } else {
                const ident = (op === ELEM.MUL || op === ELEM.DIV) ? 1 : 0;
                encB = sf ? new Float64Array(n) : new Float32Array(n);
                if (ident === 1) encB.fill(1);
            }

            const bytes = n * (sf ? 8 : 4);
            let bufA = null, bufB = null, bufO = null, params = null;
            try {
                bufA = this._storage(encA);
                bufB = this._storage(encB);
                bufO = this._outStorage(bytes);
                params = this._uniform([n, op, 0, 0]);

                const pipe = this._pipeline(sf ? 'elem_sf64' : 'elem_f32',
                                            sf ? WGSL_ELEM_SF64 : WGSL_ELEM_F32);
                const bg = this.device.createBindGroup({
                    layout: pipe.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: bufA } },
                        { binding: 1, resource: { buffer: bufB } },
                        { binding: 2, resource: { buffer: bufO } },
                        { binding: 3, resource: { buffer: params } }
                    ]
                });
                const enc = this.device.createCommandEncoder();
                const pass = enc.beginComputePass();
                pass.setPipeline(pipe);
                pass.setBindGroup(0, bg);
                const groups = Math.ceil(n / ELEM_WORKGROUP);
                if (groups > this.maxComputeWorkgroupsPerDimension) {
                    throw new Error('UNSUPPORTED: elementwise size ' + n +
                                    ' exceeds the device workgroup limit');
                }
                await this._submitDispatch(enc, pass, groups, 1, 1,
                    'elementwise ' + n + ' elements');

                const raw = await this._readback(bufO, bytes);
                this._decode(raw, outPtr, n, memory);
                return this._recordExecution(sf ? 'webgpu:elem_sf64' : 'webgpu:elem_f32');
            } finally {
                this._destroyBuffers(bufA, bufB, bufO, params);
            }
        }

        /* ---------------- reduction ---------------- */

        async reduceF64(inPtr, outPtr, n, op, memory = this.memory) {
            if (!this.supportsOperation('reduce', op)) {
                throw new Error('UNSUPPORTED: WebGPU reduction op ' + op +
                                ' has no kernel for precision tier ' + this.precision);
            }
            /* MEAN reduces as SUM then divides on the host, matching the stub
             * backend. */
            const kernelOp = (op === REDUCE.MEAN) ? REDUCE.SUM : op;
            const encIn = this._encode(inPtr, n, memory);
            const blocks = Math.min(REDUCE_MAX_BLOCKS, Math.max(1, Math.ceil(n / REDUCE_BLOCK)));
            const perBlock = Math.ceil(n / blocks);

            let bufIn = null, bufOut = null, params = null;
            try {
                bufIn = this._storage(encIn);
                bufOut = this._outStorage(blocks * 8);
                params = this._uniform([n, kernelOp, perBlock, blocks]);

                const pipe = this._pipeline('reduce_sf64', WGSL_REDUCE_SF64);
                const bg = this.device.createBindGroup({
                    layout: pipe.getBindGroupLayout(0),
                    entries: [
                        { binding: 0, resource: { buffer: bufIn } },
                        { binding: 1, resource: { buffer: bufOut } },
                        { binding: 2, resource: { buffer: params } }
                    ]
                });
                const enc = this.device.createCommandEncoder();
                const pass = enc.beginComputePass();
                pass.setPipeline(pipe);
                pass.setBindGroup(0, bg);
                await this._submitDispatch(enc, pass, Math.ceil(blocks / REDUCE_WORKGROUP), 1, 1,
                    'reduction ' + blocks + ' blocks');

                const partials = new Float64Array(await this._readback(bufOut, blocks * 8));

                /* Final cross-block fold on the host in f64, in block order,
                 * with the CPU loop's own comparisons. */
                let acc;
                switch (kernelOp) {
                    case REDUCE.PROD: acc = 1; break;
                    case REDUCE.MIN: acc = Infinity; break;
                    case REDUCE.MAX: acc = -Infinity; break;
                    default: acc = 0; break;
                }
                for (let g = 0; g < blocks; g++) {
                    const v = partials[g];
                    switch (kernelOp) {
                        case REDUCE.PROD: acc *= v; break;
                        case REDUCE.MIN: acc = v < acc ? v : acc; break;
                        case REDUCE.MAX: acc = v > acc ? v : acc; break;
                        default: acc += v; break;
                    }
                }
                if (op === REDUCE.MEAN) acc /= n;
                this._f64View(outPtr, 1, memory)[0] = acc;
                return this._recordExecution('webgpu:reduce_sf64');
            } finally {
                this._destroyBuffers(bufIn, bufOut, params);
            }
        }
    }

    /* ===================== CPU reference =====================
     * Byte-for-byte the arithmetic of lib/backend/gpu/gpu_memory_stub.cpp.
     * This is the fallback below threshold / without WebGPU, AND the
     * reference side of the differential gate. */

    const cpu = {
        matmul(mem, aPtr, bPtr, cPtr, M, K, N) {
            const A = new Float64Array(mem.buffer, aPtr, M * K);
            const B = new Float64Array(mem.buffer, bPtr, K * N);
            const C = new Float64Array(mem.buffer, cPtr, M * N);
            for (let i = 0; i < M; i++) {
                for (let j = 0; j < N; j++) {
                    let s = 0;
                    for (let k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
                    C[i * N + j] = s;
                }
            }
        },
        elementwise(mem, aPtr, bPtr, outPtr, n, op) {
            const A = new Float64Array(mem.buffer, aPtr, n);
            const B = bPtr ? new Float64Array(mem.buffer, bPtr, n) : null;
            const O = new Float64Array(mem.buffer, outPtr, n);
            for (let i = 0; i < n; i++) {
                const a = A[i];
                const b = B ? B[i] : ((op === ELEM.MUL || op === ELEM.DIV) ? 1 : 0);
                switch (op) {
                    case ELEM.ADD: O[i] = a + b; break;
                    case ELEM.SUB: O[i] = a - b; break;
                    case ELEM.MUL: O[i] = a * b; break;
                    case ELEM.DIV: O[i] = a / b; break;
                    case ELEM.NEG: O[i] = -a; break;
                    case ELEM.ABS: O[i] = Math.abs(a); break;
                    case ELEM.EXP: O[i] = Math.exp(a); break;
                    case ELEM.LOG: O[i] = Math.log(a); break;
                    case ELEM.SIN: O[i] = Math.sin(a); break;
                    case ELEM.COS: O[i] = Math.cos(a); break;
                    case ELEM.TANH: O[i] = Math.tanh(a); break;
                    case ELEM.RELU: O[i] = a > 0 ? a : 0; break;
                    case ELEM.SIGMOID: O[i] = 1 / (1 + Math.exp(-a)); break;
                    case ELEM.SQRT: O[i] = Math.sqrt(a); break;
                    case ELEM.RECIPROCAL: O[i] = 1 / a; break;
                }
            }
        },
        reduce(mem, inPtr, outPtr, n, op) {
            const I = new Float64Array(mem.buffer, inPtr, n);
            let r;
            switch (op) {
                case REDUCE.PROD: r = 1; break;
                case REDUCE.MIN: r = Infinity; break;
                case REDUCE.MAX: r = -Infinity; break;
                default: r = 0; break;
            }
            for (let i = 0; i < n; i++) {
                switch (op) {
                    case REDUCE.PROD: r *= I[i]; break;
                    case REDUCE.MIN: r = I[i] < r ? I[i] : r; break;
                    case REDUCE.MAX: r = I[i] > r ? I[i] : r; break;
                    default: r += I[i]; break;
                }
            }
            if (op === REDUCE.MEAN) r /= n;
            new Float64Array(mem.buffer, outPtr, 1)[0] = r;
        },
        batchMatmul(mem, aPtr, bPtr, cPtr, batch, M, K, N) {
            const aStride = M * K, bStride = K * N, cStride = M * N;
            for (let q = 0; q < batch; q++) {
                cpu.matmul(mem, aPtr + q * aStride * 8,
                           bPtr + q * bStride * 8,
                           cPtr + q * cStride * 8, M, K, N);
            }
        }
    };

    /* ===================== dispatch policy =====================
     *
     * The one policy every browser caller of the GPU seam uses -- the
     * compiled-WASM imports below and the Emscripten VM bridge (attachVm).
     * Returns 'gpu' when the kernel ran and its execution marker verifies,
     * 'refused' when the active tier has no kernel for the operation (the
     * caller runs the CPU path; counted and explained here), 'failed' when a
     * kernel or readback raised. A WebGPU validation error is rethrown: it is
     * a defect in a kernel launch, never a reason to quietly use the CPU. */
    async function gpuServe(backend, memory, kind, op, fn) {
        if (!backend.supportsOperation(kind, op)) {
            backend.fallbackCount++;
            backend.lastPath = 'cpu:' + kind;
            backend.diagnostics.push('CPU fallback: ' + kind +
                (op === undefined ? '' : ' op ' + op) +
                ' has no WebGPU kernel for precision tier ' + backend.precision);
            return 'refused';
        }
        try {
            const marker = await fn();
            if (marker && typeof marker === 'object' && marker.path) return 'gpu';
            throw new Error('missing WebGPU execution token');
        } catch (e) {
            if (e && e.webgpuValidation) {
                backend.diagnostics.push(e.message);
                backend.lastPath = 'webgpu:error';
                throw e;
            }
            backend.fallbackCount++;
            backend.lastPath = 'cpu:' + kind;
            backend.diagnostics.push(kind + ' failed, CPU fallback: ' + e);
            return 'failed';
        }
    }

    /* ===================== import installation =====================
     *
     * Produces the `env` entries the generated wasm imports. Call this from
     * BOTH loaders (web/eshkol-repl.js and site/static/eshkol-runtime.js):
     * scripts/check_wasm_imports.py fails the build if either one lacks an
     * import the codegen emits.
     *
     * `backend` may be null -- then every entry is the synchronous CPU
     * implementation and nothing suspends, so a JSPI-less browser still runs
     * the program correctly, just on the CPU.
     */
    function makeImports(backend, memoryRef) {
        const jspi = jspiAvailable();
        /* The loader's live memory first: one backend can serve several
         * modules on a page (the site runtime and the VM share a device). */
        const mem = () => memoryRef() || (backend && backend.memory);

        function sync(fn) { return fn; }
        function suspending(fn) {
            return jspi ? new WebAssembly.Suspending(fn) : null;
        }

        /* Each entry: if the GPU can serve this call, suspend into the async
         * kernel; otherwise run the CPU version synchronously. When JSPI is
         * unavailable we cannot suspend at all, so we install the CPU version
         * outright. */
        const useGpu = backend && backend.device && jspi;

        const entries = {};

        if (useGpu) {
            entries.eshkol_matmul_dispatch = suspending(
                async (aPtr, bPtr, cPtr, M, K, N, dtype) => {
                    M = Number(M); K = Number(K); N = Number(N);
                    if (backend.shouldUse(M * N) &&
                        await gpuServe(backend, mem(), 'matmul', undefined,
                            () => backend.matmulF64(aPtr, bPtr, cPtr, M, K, N, mem())) === 'gpu') return;
                    if (!backend.shouldUse(M * N)) { backend.fallbackCount++; backend.lastPath = 'cpu:matmul'; }
                    cpu.matmul(mem(), aPtr, bPtr, cPtr, M, K, N);
                });

            entries.eshkol_gpu_elementwise_f64 = suspending(
                async (aPtr, bPtr, outPtr, n, op) => {
                    n = Number(n); op = Number(op);
                    if (backend.shouldUse(n) &&
                        await gpuServe(backend, mem(), 'elementwise', op,
                            () => backend.elementwiseF64(aPtr, bPtr, outPtr, n, op, mem())) === 'gpu') return 0;
                    if (!backend.shouldUse(n)) { backend.fallbackCount++; backend.lastPath = 'cpu:elementwise'; }
                    cpu.elementwise(mem(), aPtr, bPtr, outPtr, n, op);
                    return 0;
                });

            entries.eshkol_gpu_reduce_f64 = suspending(
                async (inPtr, outPtr, n, op) => {
                    n = Number(n); op = Number(op);
                    if (backend.shouldUse(n) &&
                        await gpuServe(backend, mem(), 'reduce', op,
                            () => backend.reduceF64(inPtr, outPtr, n, op, mem())) === 'gpu') return 0;
                    if (!backend.shouldUse(n)) { backend.fallbackCount++; backend.lastPath = 'cpu:reduce'; }
                    cpu.reduce(mem(), inPtr, outPtr, n, op);
                    return 0;
                });
        } else {
            entries.eshkol_matmul_dispatch = sync(
                (aPtr, bPtr, cPtr, M, K, N, dtype) => {
                    cpu.matmul(mem(), aPtr, bPtr, cPtr, Number(M), Number(K), Number(N));
                });
            entries.eshkol_gpu_elementwise_f64 = sync(
                (aPtr, bPtr, outPtr, n, op) => {
                    cpu.elementwise(mem(), aPtr, bPtr, outPtr, Number(n), Number(op));
                    return 0;
                });
            entries.eshkol_gpu_reduce_f64 = sync(
                (inPtr, outPtr, n, op) => {
                    cpu.reduce(mem(), inPtr, outPtr, Number(n), Number(op));
                    return 0;
                });
        }

        /* Batched matmul has no browser WGSL kernel yet. Keep the import
         * callable and route it through the CPU reference; it must never be
         * mistaken for a GPU dispatch. */
        entries.eshkol_batch_matmul_dispatch = (aPtr, bPtr, cPtr, batch, M, K, N, dtype) =>
            cpu.batchMatmul(mem(), aPtr, bPtr, cPtr,
                            Number(batch), Number(M), Number(K), Number(N));

        /* Query surface -- the C-side predicate mirrored for generated code
         * and for host tooling. Always synchronous. */
        entries.eshkol_gpu_init = () => (backend && backend.device) ? 1 : 0;
        entries.eshkol_gpu_shutdown = () => {};
        entries.eshkol_gpu_get_backend = () => backend ? backend.getBackend() : ESHKOL_GPU_NONE;
        entries.eshkol_gpu_backend_available = (b) =>
            (Number(b) === ESHKOL_GPU_WEBGPU && backend && backend.device) ? 1 : 0;
        entries.eshkol_gpu_supports_f64 = () => 0;
        entries.eshkol_gpu_has_fp64 = () => (backend && backend.hasFp64()) ? 1 : 0;
        entries.eshkol_gpu_should_use = (n) =>
            (backend && backend.shouldUse(Number(n))) ? 1 : 0;
        entries.eshkol_gpu_set_threshold = (t) => { if (backend) backend.setThreshold(Number(t)); };
        entries.eshkol_gpu_get_threshold = () => backend ? backend.threshold : DEFAULT_THRESHOLD;

        return entries;
    }


    /* ===================== Emscripten-built VM (ADR-0029) =====================
     *
     * The bytecode VM's tensor natives call the ordinary GPU seam
     * (lib/backend/vm_gpu_dispatch.h -> eshkol_gpu_*), which the wasm build
     * implements in lib/backend/gpu/gpu_memory_webgpu.cpp. That file's compute
     * imports are synchronous "no device" stubs; attachVm() installs this
     * bridge in their place, as WebAssembly.Suspending imports, and wraps the
     * VM's entry exports with WebAssembly.promising -- the same JSPI boundary
     * the compiled-WASM loaders use. Without JSPI or a device nothing is
     * replaced, the status says why, and the VM runs its CPU path unchanged. */

    /* C import name -> bridge method. */
    const VM_COMPUTE_IMPORTS = {
        eshkol_webgpu_js_matmul: 'matmul',
        eshkol_webgpu_js_elementwise: 'elementwise',
        eshkol_webgpu_js_reduce: 'reduce'
    };
    /* Exports that run Eshkol code and so may reach a suspending import. */
    const VM_ENTRY_EXPORTS = ['repl_eval', 'run_program', 'run_program_at'];
    /* Bridge status codes, gpu_memory_webgpu.cpp. */
    const VM_OK = 0, VM_DECLINED = 2, VM_THREW = 3;

    function makeVmBridge(backend, memoryRef) {
        const code = async (kind, op, fn) => {
            const r = await gpuServe(backend, memoryRef(), kind, op, fn);
            return r === 'gpu' ? VM_OK : r === 'refused' ? VM_DECLINED : VM_THREW;
        };
        return {
            backend,
            deviceReady: () => (backend.device ? 1 : 0),
            threshold: () => backend.threshold,
            setThreshold: (t) => backend.setThreshold(Number(t)),
            shouldUse: (n) => (backend.shouldUse(Number(n)) ? 1 : 0),
            hasFp64: () => (backend.hasFp64() ? 1 : 0),
            noteFallback: (what) => {
                backend.fallbackCount++;
                backend.lastPath = 'cpu:' + what;
                backend.diagnostics.push('CPU fallback: ' + what + ' has no WebGPU kernel');
            },
            matmul: (a, b, c, M, K, N) => code('matmul', undefined,
                () => backend.matmulF64(a, b, c, Number(M), Number(K), Number(N), memoryRef())),
            elementwise: (a, b, o, n, op) => code('elementwise', Number(op),
                () => backend.elementwiseF64(a, b, o, Number(n), Number(op), memoryRef())),
            reduce: (i, o, n, op) => code('reduce', Number(op),
                () => backend.reduceF64(i, o, Number(n), Number(op), memoryRef()))
        };
    }

    /* Prepare an Emscripten module argument (the object passed to the
     * EshkolVM factory) so the VM dispatches to `backend`. Returns the same
     * object; `moduleArg.eshkolWebGPUStatus` is { ok, reason } either way.
     * opts.wasmUrl overrides where the .wasm is fetched from. */
    function attachVm(moduleArg, backend, opts) {
        const o = opts || {};
        const m = moduleArg || {};
        const hasDevice = Boolean(backend && backend.device);
        const hasJspi = jspiAvailable();
        m.eshkolWebGPUStatus = hasDevice && hasJspi ? { ok: true, reason: '' } : {
            ok: false, reason: !hasDevice
                ? (backend ? 'WebGPU device lost' : 'no WebGPU backend (navigator.gpu, adapter or device unavailable)')
                : 'JSPI unavailable (WebAssembly.Suspending missing); the VM runs on the CPU'
        };
        if (!hasJspi || (!hasDevice && !o.guestTimers)) return m;
        let memory = null;
        const bridge = hasDevice ? makeVmBridge(backend, () => memory) : null;
        const wasmUrl = o.wasmUrl ||
            (typeof m.locateFile === 'function' ? m.locateFile('eshkol-vm.wasm', '') : 'eshkol-vm.wasm');
        if (bridge) m.eshkolWebGPUBridge = bridge;
        m.instantiateWasm = (imports, receive) => {
            const env = imports.env || {};
            if (o.guestTimers && typeof env.eshkol_guest_wait_ms === 'function') {
                env.eshkol_guest_wait_ms = new WebAssembly.Suspending(ms =>
                    new Promise(resolve => setTimeout(() => resolve(1), ms)));
            }
            if (bridge) {
                for (const [name, method] of Object.entries(VM_COMPUTE_IMPORTS)) {
                    if (!(name in env)) throw new Error('eshkol-vm.wasm has no ' + name + ' import');
                    env[name] = new WebAssembly.Suspending(bridge[method]);
                }
            }
            const bytes = m.wasmBinary ? Promise.resolve(m.wasmBinary)
                : fetch(wasmUrl).then((r) => {
                    if (!r.ok) throw new Error('fetch ' + wasmUrl + ': HTTP ' + r.status);
                    return r.arrayBuffer();
                });
            bytes.then((b) => WebAssembly.instantiate(b, imports)).then(({ instance, module }) => {
                memory = instance.exports.memory;
                const exports = Object.assign({}, instance.exports);
                for (const name of VM_ENTRY_EXPORTS) {
                    if (typeof exports[name] === 'function') {
                        exports[name] = WebAssembly.promising(exports[name]);
                    }
                }
                receive({ exports }, module);
            }).catch((e) => {
                if (typeof m.onAbort === 'function') m.onAbort(e);
                else console.error('eshkol-vm instantiation failed:', e);
            });
            return {};
        };
        return m;
    }

    const browserVmAssets = typeof document === 'object' && document.currentScript
        ? document.currentScript.src : undefined;
    const fallbackFactories = new Map();

    function asyncifyFactory(url) {
        if (!fallbackFactories.has(url)) {
            const pending = new Promise((resolve, reject) => {
                const script = document.createElement('script');
                script.src = url;
                script.onload = () => typeof globalThis.EshkolVMAsyncify === 'function'
                    ? resolve(globalThis.EshkolVMAsyncify) : reject(new Error('missing EshkolVMAsyncify factory'));
                script.onerror = () => reject(new Error('unable to load ' + url));
                document.head.appendChild(script);
            });
            fallbackFactories.set(url, pending);
            pending.catch(() => fallbackFactories.delete(url));
        }
        return fallbackFactories.get(url);
    }

    async function openVm(moduleArg = {}, backend = null, opts = {}) {
        const url = new URL(opts.loader || 'eshkol-vm.js', browserVmAssets || document.baseURI);
        let factory = opts.factory || globalThis.EshkolVM;
        const m = moduleArg;
        if (m.eshkolGuestFilesystem === undefined) m.eshkolGuestFilesystem = true;
        const asyncify = !jspiAvailable();
        if (asyncify) {
            const fallback = new URL('eshkol-vm-asyncify.js', url);
            factory = opts.asyncifyFactory || await asyncifyFactory(fallback.href);
            m.eshkolWebGPUStatus = { ok: false, reason: 'VM uses Asyncify with CPU tensor operations' };
        } else {
            const wasmUrl = new URL(url.href);
            wasmUrl.pathname = wasmUrl.pathname.replace(/\.js$/, '.wasm');
            attachVm(m, backend, { guestTimers: true, wasmUrl: opts.wasmUrl || wasmUrl.href });
        }
        if (typeof factory !== 'function') throw new Error('missing Eshkol VM factory');
        const previousAbort = m.onAbort;
        let failed;
        const abort = new Promise((_, reject) => { failed = reject; });
        m.onAbort = reason => {
            failed(reason instanceof Error ? reason : new Error(String(reason)));
            if (previousAbort) previousAbort(reason);
        };
        const vm = await Promise.race([abort, factory(m)]);
        vm.__eshkolAsyncify = asyncify;
        return vm;
    }

    /* Keep all string arguments allocated until an asynchronous call finishes. */
    async function vmInvoke(vm, name, ...args) {
        const resultType = name === 'repl_eval' ? 'string' :
            (name === 'run_program' || name === 'run_program_at' ? 'number' : null);
        if (vm.__eshkolAsyncify) {
            return vm.ccall(name, resultType, args.map(() => 'string'), args, { async: true });
        }
        const allocated = [];
        try {
            for (const arg of args) allocated.push(vm.stringToNewUTF8(String(arg)));
            const result = await vm['_' + name](...allocated);
            if (resultType === 'string') return result ? vm.UTF8ToString(result) : '';
            return result;
        } finally {
            for (const ptr of allocated) vm._free(ptr);
        }
    }

    /* Run `fn` with exclusive use of the VM. A suspended evaluation owns the
     * VM's shadow stack until it resumes, so every call into a VM that may
     * suspend is serialised through this per-module queue. */
    function vmSerial(vm, fn) {
        const next = (vm.__eshkolVmQueue || Promise.resolve()).then(fn, fn);
        vm.__eshkolVmQueue = next.catch(() => {});
        return next;
    }

    function vmCall(vm, name, ...args) {
        return vmSerial(vm, () => vmInvoke(vm, name, ...args));
    }

    /* Wrap an instantiated module's entry export so JSPI can suspend inside
     * it. Without this the suspending imports throw on first call. */
    function promisingEntry(fn) {
        if (typeof WebAssembly.promising === 'function') {
            return WebAssembly.promising(fn);
        }
        return fn;
    }

    function promisingTableEntry(table, index) {
        const fn = table && table.get(index);
        if (typeof fn !== 'function') throw new Error('missing WASM callback ' + index);
        return promisingEntry(fn);
    }

    /* A WebAssembly.Instance exports object is not replaceable in place. Build
     * a public export facade so every synchronous wasm entry that can reach a
     * suspending GPU import is paired with WebAssembly.promising. Keeping the
     * non-function exports (memory, tables, globals) intact preserves the
     * loader ABI. */
    function promisingExports(exports) {
        if (!jspiAvailable()) return exports;
        const wrapped = {};
        for (const [name, value] of Object.entries(exports)) {
            wrapped[name] = typeof value === 'function' ? promisingEntry(value) : value;
        }
        return wrapped;
    }

    function jspiAvailable() {
        return typeof WebAssembly.Suspending === 'function' &&
               typeof WebAssembly.promising === 'function';
    }

    return {
        EshkolWebGPU,
        create: EshkolWebGPU.create,
        makeImports,
        makeVmBridge,
        attachVm,
        openVm,
        vmCall,
        vmInvoke,
        vmSerial,
        promisingEntry,
        promisingTableEntry,
        promisingExports,
        jspiAvailable,
        cpu,
        ELEM,
        SF64_ELEM_OPS,
        WGSL_SF64,
        WGSL_ELEM_SF64,
        REDUCE,
        DEFAULT_THRESHOLD,
        GPU_GATE_TOL,
        FAST_GATE_TOL,
        ESHKOL_GPU_WEBGPU
    };
});
