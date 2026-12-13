#!/usr/bin/env python3
"""Compile Eshkol Visual Studio kernels (site/src/visuals/*.esk) to WebGPU WGSL
using Eshkol's zero-LLVM C99 symbolic AD & WGSL emitter
(lib/backend/vm_wgsl_emitter.c + lib/backend/gpu_law_emitter.c).

Outputs:
  - site/static/shaders/<id>.wgsl
  - site/static/shaders/visuals_manifest.json

Usage:
  python3 site/scripts/build_visual_shaders.py
  python3 site/scripts/build_visual_shaders.py --check
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VISUALS_DIR = ROOT / "site" / "src" / "visuals"
SHADERS_DIR = ROOT / "site" / "static" / "shaders"
MANIFEST_PATH = SHADERS_DIR / "visuals_manifest.json"


class EshkolSymArena(ctypes.Structure):
    _fields_ = [
        ("head", ctypes.c_void_p),
        ("total_nodes", ctypes.c_size_t),
    ]


class EshkolWgslBuf(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
        ("oom", ctypes.c_int),
    ]


class EshkolWgslEmitter:
    """Thin ctypes wrapper around lib/backend/{vm_wgsl_emitter,gpu_law_emitter}.c."""

    def __init__(self, tmpdir: Path) -> None:
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        lib_path = tmpdir / f"libeshkol_wgsl_emitter{ext}"
        cmd = [
            os.environ.get("CC", "cc"),
            "-std=c99",
            "-O2",
            "-ffp-contract=off",
            "-shared",
            "-fPIC",
            f"-I{ROOT / 'inc'}",
            str(ROOT / "lib" / "backend" / "vm_wgsl_emitter.c"),
            str(ROOT / "lib" / "backend" / "gpu_law_emitter.c"),
            "-lm",
            "-o",
            str(lib_path),
        ]
        subprocess.run(cmd, check=True)
        lib = ctypes.CDLL(str(lib_path))

        lib.eshkol_sym_arena_init.argtypes = [ctypes.POINTER(EshkolSymArena)]
        lib.eshkol_sym_arena_init.restype = None

        lib.eshkol_sym_arena_free.argtypes = [ctypes.POINTER(EshkolSymArena)]
        lib.eshkol_sym_arena_free.restype = None

        lib.eshkol_wgsl_buf_init.argtypes = [ctypes.POINTER(EshkolWgslBuf)]
        lib.eshkol_wgsl_buf_init.restype = None

        lib.eshkol_wgsl_buf_free.argtypes = [ctypes.POINTER(EshkolWgslBuf)]
        lib.eshkol_wgsl_buf_free.restype = None

        lib.eshkol_sym_parse_esk_define.argtypes = [
            ctypes.POINTER(EshkolSymArena),
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.eshkol_sym_parse_esk_define.restype = ctypes.c_int

        lib.eshkol_sym_diff.argtypes = [
            ctypes.POINTER(EshkolSymArena),
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.eshkol_sym_diff.restype = ctypes.c_void_p

        lib.eshkol_sym_simplify.argtypes = [
            ctypes.POINTER(EshkolSymArena),
            ctypes.c_void_p,
        ]
        lib.eshkol_sym_simplify.restype = ctypes.c_void_p

        lib.eshkol_wgsl_emit_expr.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(EshkolWgslBuf),
        ]
        lib.eshkol_wgsl_emit_expr.restype = ctypes.c_int

        self.lib = lib

    def emit_define(
        self,
        esk_source: str,
        define_name: str,
        var_names: list[str],
        diff_wrt: list[str] | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Parse an Eshkol `(define ...)` and emit WGSL for the primal expression
        plus any requested exact symbolic derivatives."""
        arena = EshkolSymArena()
        self.lib.eshkol_sym_arena_init(ctypes.byref(arena))
        try:
            c_vars = (ctypes.c_char_p * len(var_names))(
                *[v.encode("utf-8") for v in var_names]
            )
            node = ctypes.c_void_p()
            st = self.lib.eshkol_sym_parse_esk_define(
                ctypes.byref(arena),
                esk_source.encode("utf-8"),
                define_name.encode("utf-8"),
                c_vars,
                len(var_names),
                ctypes.byref(node),
            )
            if st != 0 or not node.value:
                raise RuntimeError(
                    f"eshkol_sym_parse_esk_define failed for {define_name} (status={st})"
                )

            simp = self.lib.eshkol_sym_simplify(ctypes.byref(arena), node)
            if not simp:
                raise RuntimeError(f"eshkol_sym_simplify failed for {define_name}")

            primal_wgsl = self._emit_expr(simp)
            derivs: dict[str, str] = {}
            for wrt in diff_wrt or []:
                dst = ctypes.c_int(0)
                dnode = self.lib.eshkol_sym_diff(
                    ctypes.byref(arena),
                    simp,
                    wrt.encode("utf-8"),
                    ctypes.byref(dst),
                )
                if dst.value != 0 or not dnode:
                    raise RuntimeError(
                        f"eshkol_sym_diff failed for d({define_name})/d({wrt}) (status={dst.value})"
                    )
                derivs[wrt] = self._emit_expr(dnode)
            return primal_wgsl, derivs
        finally:
            self.lib.eshkol_sym_arena_free(ctypes.byref(arena))

    def _emit_expr(self, node: ctypes.c_void_p) -> str:
        buf = EshkolWgslBuf()
        self.lib.eshkol_wgsl_buf_init(ctypes.byref(buf))
        try:
            st = self.lib.eshkol_wgsl_emit_expr(node, b"u", ctypes.byref(buf))
            if st != 0 or buf.oom or not buf.data:
                raise RuntimeError(f"eshkol_wgsl_emit_expr failed (status={st})")
            return ctypes.string_at(buf.data, buf.len).decode("utf-8")
        finally:
            self.lib.eshkol_wgsl_buf_free(ctypes.byref(buf))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def provenance_header(esk_rel: str, esk_sha: str, symbols: list[str]) -> str:
    sym_list = ", ".join(symbols)
    return (
        f"// Generated by site/scripts/build_visual_shaders.py\n"
        f"// Source: {esk_rel} (SHA-256: {esk_sha})\n"
        f"// Emitter: lib/backend/vm_wgsl_emitter.c + lib/backend/gpu_law_emitter.c\n"
        f"// Emitted Eshkol symbols: {sym_list}\n"
        f"// Do not edit by hand; regenerate from .esk source.\n\n"
    )


FULLSCREEN_BLIT_WGSL = """
@group(0) @binding(4) var<storage, read> display_pixels: array<u32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>((p.x + 1.0) * 0.5, (1.0 - p.y) * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let w = u32(u.width);
    let h = u32(u.height);
    let px = min(w - 1u, u32(clamp(in.uv.x, 0.0, 0.999999) * f32(w)));
    let py = min(h - 1u, u32(clamp(in.uv.y, 0.0, 0.999999) * f32(h)));
    let packed = display_pixels[py * w + px];
    let r = f32(packed & 0xFFu) / 255.0;
    let g = f32((packed >> 8u) & 0xFFu) / 255.0;
    let b = f32((packed >> 16u) & 0xFFu) / 255.0;
    return vec4<f32>(r, g, b, 1.0);
}
"""


def pack_rgba_helper() -> str:
    return """
fn pack_rgba(r: f32, g: f32, b: f32) -> u32 {
    let ri = u32(clamp(r, 0.0, 1.0) * 255.0);
    let gi = u32(clamp(g, 0.0, 1.0) * 255.0);
    let bi = u32(clamp(b, 0.0, 1.0) * 255.0);
    return ri | (gi << 8u) | (bi << 16u) | (255u << 24u);
}
"""


def build_ad_shader(emitter: EshkolWgslEmitter, esk_src: str, esk_sha: str) -> str:
    vars_ad = ["x", "y", "t", "beta", "ax", "ay"]
    primal, derivs = emitter.emit_define(
        esk_src, "ad-field", vars_ad, diff_wrt=["x", "y"]
    )
    header = provenance_header(
        "site/src/visuals/ad_gradient_landscape.esk",
        esk_sha,
        ["ad-field", "d(ad-field)/dx", "d(ad-field)/dy"],
    )
    return (
        header
        + f"""struct Uniforms {{
    width: f32,
    height: f32,
    time: f32,
    p0: f32, // beta (smoothness)
    p1: f32, // speed
    p2: f32, // isoline freq
    px: f32, // pointer x
    py: f32, // pointer y
}};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;

// Verbatim Eshkol-emitted primal field & exact symbolic AD derivatives:
fn eshkol_ad_field(x: f32, y: f32, t: f32, beta: f32, ax: f32, ay: f32) -> f32 {{
    return {primal};
}}

fn eshkol_ad_df_dx(x: f32, y: f32, t: f32, beta: f32, ax: f32, ay: f32) -> f32 {{
    return {derivs['x']};
}}

fn eshkol_ad_df_dy(x: f32, y: f32, t: f32, beta: f32, ax: f32, ay: f32) -> f32 {{
    return {derivs['y']};
}}
"""
        + pack_rgba_helper()
        + """
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.width);
    let h = u32(u.height);
    if (gid.x >= w || gid.y >= h) { return; }

    let aspect = u.width / u.height;
    let x = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect;
    let y = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0);
    let t = u.time;
    let beta = u.p0;
    let contours = u.p2;
    let ax = u.px;
    let ay = u.py;

    let d = eshkol_ad_field(x, y, t, beta, ax, ay);
    let gx = eshkol_ad_df_dx(x, y, t, beta, ax, ay);
    let gy = eshkol_ad_df_dy(x, y, t, beta, ax, ay);
    let gn = sqrt(gx * gx + gy * gy) + 1e-5;
    let nx = gx / gn;
    let ny = gy / gn;
    let light = max(0.0, nx * 0.58 - ny * 0.72 + 0.44);

    var r: f32;
    var g: f32;
    var b: f32;
    if (d < 0.0) {
        let rim = exp(d * 5.2);
        let spec = pow(light, 5.0) * 0.52;
        r = (38.0 + light * 172.0 + rim * 48.0 + spec * 120.0) / 255.0;
        g = (34.0 + light * 132.0 + rim * 40.0 + spec * 95.0) / 255.0;
        b = (28.0 + light * 64.0 + rim * 26.0 + spec * 45.0) / 255.0;
    } else {
        let iso = 0.5 + 0.5 * cos(d * contours * 3.14159265);
        let line = pow(iso, 10.0) * exp(-d * 1.45);
        let glow = exp(-d * 6.5);
        r = (9.0 + glow * 80.0 + line * 42.0) / 255.0;
        g = (12.0 + glow * 115.0 + line * 145.0) / 255.0;
        b = (19.0 + glow * 110.0 + line * 140.0) / 255.0;
    }
    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);
}
"""
        + FULLSCREEN_BLIT_WGSL
    )


def build_wave_shader(emitter: EshkolWgslEmitter, esk_src: str, esk_sha: str) -> str:
    vars_wave = ["x", "y", "t", "freq", "damp", "sx", "sy"]
    primal, derivs = emitter.emit_define(
        esk_src, "wave-field", vars_wave, diff_wrt=["x", "y"]
    )
    header = provenance_header(
        "site/src/visuals/wave_interference.esk",
        esk_sha,
        ["wave-field", "d(wave-field)/dx", "d(wave-field)/dy"],
    )
    return (
        header
        + f"""struct Uniforms {{
    width: f32,
    height: f32,
    time: f32,
    p0: f32, // frequency
    p1: f32, // damping
    p2: f32, // speed
    px: f32, // source 3 x
    py: f32, // source 3 y
}};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;

// Verbatim Eshkol-emitted 2D wave interference field & exact symbolic AD gradient:
fn eshkol_wave_field(x: f32, y: f32, t: f32, freq: f32, damp: f32, sx: f32, sy: f32) -> f32 {{
    return {primal};
}}

fn eshkol_wave_du_dx(x: f32, y: f32, t: f32, freq: f32, damp: f32, sx: f32, sy: f32) -> f32 {{
    return {derivs['x']};
}}

fn eshkol_wave_du_dy(x: f32, y: f32, t: f32, freq: f32, damp: f32, sx: f32, sy: f32) -> f32 {{
    return {derivs['y']};
}}
"""
        + pack_rgba_helper()
        + """
@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.width);
    let h = u32(u.height);
    if (gid.x >= w || gid.y >= h) { return; }

    let aspect = u.width / u.height;
    let x = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect;
    let y = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0);
    let t = u.time;
    let freq = u.p0;
    let damp = u.p1;
    let sx = u.px;
    let sy = u.py;

    let v_raw = eshkol_wave_field(x, y, t, freq, damp, sx, sy);
    let gx = eshkol_wave_du_dx(x, y, t, freq, damp, sx, sy);
    let gy = eshkol_wave_du_dy(x, y, t, freq, damp, sx, sy);
    let slope = clamp(sqrt(gx * gx + gy * gy) * 0.035, 0.0, 0.45);

    let v = clamp(v_raw * 1.15, -1.0, 1.0);
    let contour = pow(0.5 + 0.5 * cos(v * 14.0), 12.0) * abs(v) * 0.24;

    var r: f32;
    var g: f32;
    var b: f32;
    if (v >= 0.0) {
        r = 0.043 + v * 0.83 + contour + slope * 0.30;
        g = 0.055 + v * 0.66 + contour + slope * 0.22;
        b = 0.086 + v * 0.32 + contour + slope * 0.14;
    } else {
        let a = -v;
        r = 0.043 + a * 0.31 + contour + slope * 0.12;
        g = 0.055 + a * 0.82 + contour + slope * 0.26;
        b = 0.086 + a * 0.77 + contour + slope * 0.28;
    }
    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);
}
"""
        + FULLSCREEN_BLIT_WGSL
    )


def build_orbital_shader(emitter: EshkolWgslEmitter, esk_src: str, esk_sha: str) -> str:
    vars_orb = ["x", "y", "mu", "sep"]
    pot, pot_derivs = emitter.emit_define(
        esk_src, "orbital-potential", vars_orb, diff_wrt=["x", "y"]
    )
    header = provenance_header(
        "site/src/visuals/orbital_nbody.esk",
        esk_sha,
        [
            "orbital-potential",
            "d(orbital-potential)/dx",
            "d(orbital-potential)/dy",
        ],
    )
    return (
        header
        + f"""struct Uniforms {{
    width: f32,
    height: f32,
    time: f32,
    p0: f32, // mass ratio mu
    p1: f32, // step size dt
    p2: f32, // binary separation sep
    px: f32, // pointer x
    py: f32, // pointer y
}};

// 24 orbiting bodies; each has vec4(x, y, vx, vy) at index b,
// plus 32 trail vec2<f32> points stored in trails[b * 32 + k].
const NUM_BODIES: u32 = 24u;
const TRAIL_LEN: u32 = 32u;

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> bodies: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> trails: array<vec2<f32>>;

// Verbatim Eshkol-emitted potential & exact symbolic AD conservative forces:
fn eshkol_orbital_potential(x: f32, y: f32, mu: f32, sep: f32) -> f32 {{
    return {pot};
}}

fn eshkol_orbital_dv_dx(x: f32, y: f32, mu: f32, sep: f32) -> f32 {{
    return {pot_derivs['x']};
}}

fn eshkol_orbital_dv_dy(x: f32, y: f32, mu: f32, sep: f32) -> f32 {{
    return {pot_derivs['y']};
}}
"""
        + pack_rgba_helper()
        + """
// Symplectic Velocity-Verlet integrator driven by exact -dV/dx, -dV/dy
@compute @workgroup_size(24)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= NUM_BODIES) { return; }

    var st = bodies[idx];
    let mu = u.p0;
    let dt = u.p1;
    let sep = u.p2;

    for (var s = 0u; s < 2u; s = s + 1u) {
        let ax0 = -eshkol_orbital_dv_dx(st.x, st.y, mu, sep);
        let ay0 = -eshkol_orbital_dv_dy(st.x, st.y, mu, sep);
        let vxh = st.z + 0.5 * dt * ax0;
        let vyh = st.w + 0.5 * dt * ay0;
        let xn = st.x + dt * vxh;
        let yn = st.y + dt * vyh;
        let ax1 = -eshkol_orbital_dv_dx(xn, yn, mu, sep);
        let ay1 = -eshkol_orbital_dv_dy(xn, yn, mu, sep);
        st = vec4<f32>(xn, yn, vxh + 0.5 * dt * ax1, vyh + 0.5 * dt * ay1);
    }

    // Soft bound so escaped bodies respawn on fresh bound orbits
    if (st.x * st.x + st.y * st.y > 16.0) {
        let a = f32(idx) * 0.261799 + u.time * 0.3;
        let r = 0.72 + 0.38 * fract(f32(idx) * 0.37);
        st = vec4<f32>(r * cos(a), r * sin(a), -0.92 * sin(a), 0.92 * cos(a));
    }
    bodies[idx] = st;

    let base = idx * TRAIL_LEN;
    for (var k = TRAIL_LEN - 1u; k > 0u; k = k - 1u) {
        trails[base + k] = trails[base + k - 1u];
    }
    trails[base] = st.xy;
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.width);
    let h = u32(u.height);
    if (gid.x >= w || gid.y >= h) { return; }

    let aspect = u.width / u.height;
    let wx = ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect * 1.45;
    let wy = ((f32(gid.y) + 0.5) / u.height * 2.0 - 1.0) * 1.45;
    let mu = u.p0;
    let sep = u.p2;

    // Equipotential background contours via Eshkol-emitted potential
    let pot = eshkol_orbital_potential(wx, wy, mu, sep);
    let iso = pow(0.5 + 0.5 * cos(pot * 10.0), 14.0) * 0.11;
    var r = 0.028 + iso * 0.45;
    var g = 0.036 + iso * 0.62;
    var b = 0.055 + iso * 0.75;

    // Two binary primary stars
    let s1 = vec2<f32>(-mu * sep, 0.0);
    let s2 = vec2<f32>((1.0 - mu) * sep, 0.0);
    let d1 = length(vec2<f32>(wx, wy) - s1);
    let d2 = length(vec2<f32>(wx, wy) - s2);
    let glow1 = exp(-d1 * 11.0) * (1.0 - mu + 0.35);
    let glow2 = exp(-d2 * 11.0) * (mu + 0.35);
    r += glow1 * 0.92 + glow2 * 0.35;
    g += glow1 * 0.72 + glow2 * 0.86;
    b += glow1 * 0.34 + glow2 * 0.82;

    // Glowing symplectic trajectories from GPU storage buffer
    let p = vec2<f32>(wx, wy);
    for (var bi = 0u; bi < NUM_BODIES; bi = bi + 1u) {
        let base = bi * TRAIL_LEN;
        let head = bodies[bi];
        let energy = 0.5 * (head.z * head.z + head.w * head.w) + eshkol_orbital_potential(head.x, head.y, mu, sep);
        let tc = clamp((energy + 1.4) / 1.8, 0.0, 1.0);
        let cr = mix(0.31, 0.91, tc);
        let cg = mix(0.82, 0.78, tc);
        let cb = mix(0.77, 0.48, tc);

        let hd = length(p - head.xy);
        let hglow = exp(-hd * 34.0) * 0.85;
        r += hglow * cr;
        g += hglow * cg;
        b += hglow * cb;

        for (var k = 0u; k < TRAIL_LEN; k = k + 2u) {
            let tp = trails[base + k];
            let td = length(p - tp);
            if (td < 0.055) {
                let fade = 1.0 - f32(k) / f32(TRAIL_LEN);
                let tg = exp(-td * 58.0) * fade * 0.36;
                r += tg * cr;
                g += tg * cg;
                b += tg * cb;
            }
        }
    }

    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);
}
"""
        + FULLSCREEN_BLIT_WGSL
    )


def build_lorenz_shader(emitter: EshkolWgslEmitter, esk_src: str, esk_sha: str) -> str:
    vars_lor = ["x", "y", "z", "rho", "sigma", "beta"]
    dx_wgsl, _ = emitter.emit_define(esk_src, "lorenz-dx", vars_lor)
    dy_wgsl, dy_derivs = emitter.emit_define(
        esk_src, "lorenz-dy", vars_lor, diff_wrt=["rho"]
    )
    dz_wgsl, _ = emitter.emit_define(esk_src, "lorenz-dz", vars_lor)
    header = provenance_header(
        "site/src/visuals/lorenz_attractor.esk",
        esk_sha,
        ["lorenz-dx", "lorenz-dy", "lorenz-dz", "d(lorenz-dy)/drho"],
    )
    return (
        header
        + f"""struct Uniforms {{
    width: f32,
    height: f32,
    time: f32,
    p0: f32, // rho
    p1: f32, // sigma
    p2: f32, // beta
    px: f32, // yaw / pointer x
    py: f32, // pointer active flag (> 0.5)
}};

const TRAIL_PTS: u32 = 384u;

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read_write> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> trail: array<vec4<f32>>;

// Verbatim Eshkol-emitted Lorenz vector field & symbolic AD sensitivity:
fn eshkol_lorenz_dx(x: f32, y: f32, z: f32, rho: f32, sigma: f32, beta: f32) -> f32 {{
    return {dx_wgsl};
}}

fn eshkol_lorenz_dy(x: f32, y: f32, z: f32, rho: f32, sigma: f32, beta: f32) -> f32 {{
    return {dy_wgsl};
}}

fn eshkol_lorenz_dz(x: f32, y: f32, z: f32, rho: f32, sigma: f32, beta: f32) -> f32 {{
    return {dz_wgsl};
}}

fn eshkol_lorenz_ddy_drho(x: f32, y: f32, z: f32, rho: f32, sigma: f32, beta: f32) -> f32 {{
    return {dy_derivs['rho']};
}}
"""
        + pack_rgba_helper()
        + """
fn lorenz_rhs(p: vec3<f32>, rho: f32, sigma: f32, beta: f32) -> vec3<f32> {
    return vec3<f32>(
        eshkol_lorenz_dx(p.x, p.y, p.z, rho, sigma, beta),
        eshkol_lorenz_dy(p.x, p.y, p.z, rho, sigma, beta),
        eshkol_lorenz_dz(p.x, p.y, p.z, rho, sigma, beta)
    );
}

@compute @workgroup_size(1)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x > 0u) { return; }
    let rho = u.p0;
    let sigma = u.p1;
    let beta = u.p2;
    let dt = 0.008;

    var cur = trail[0].xyz;
    for (var s = 0u; s < 4u; s = s + 1u) {
        let k1 = lorenz_rhs(cur, rho, sigma, beta);
        let k2 = lorenz_rhs(cur + 0.5 * dt * k1, rho, sigma, beta);
        let k3 = lorenz_rhs(cur + 0.5 * dt * k2, rho, sigma, beta);
        let k4 = lorenz_rhs(cur + dt * k3, rho, sigma, beta);
        cur = cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if (abs(cur.x) > 500.0 || abs(cur.y) > 500.0 || abs(cur.z) > 500.0) {
            cur = vec3<f32>(0.1, 0.0, 0.0);
        }
        for (var i = TRAIL_PTS - 1u; i > 0u; i = i - 1u) {
            trail[i] = trail[i - 1u];
        }
        let sens = eshkol_lorenz_ddy_drho(cur.x, cur.y, cur.z, rho, sigma, beta);
        trail[0] = vec4<f32>(cur, sens);
    }
}

fn dist_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let denom = dot(ab, ab) + 1e-6;
    let t = clamp(dot(p - a, ab) / denom, 0.0, 1.0);
    return length(p - (a + ab * t));
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(u.width);
    let h = u32(u.height);
    if (gid.x >= w || gid.y >= h) { return; }

    let aspect = u.width / u.height;
    let p = vec2<f32>(
        ((f32(gid.x) + 0.5) / u.width * 2.0 - 1.0) * aspect * 28.0,
        (0.54 - (f32(gid.y) + 0.5) / u.height) * 52.0
    );

    let yaw = select(0.55 + u.time * 0.28, u.px * 1.4, u.py > 0.5);
    let cy = cos(yaw);
    let sy = sin(yaw);

    var r = 0.027;
    var g = 0.035;
    var b = 0.051;

    var prev_proj = vec2<f32>(
        trail[0].x * cy - trail[0].y * sy,
        trail[0].z - 25.0
    );
    let hd = length(p - prev_proj);
    let hglow = exp(-hd * 1.15);
    r += hglow * 0.95;
    g += hglow * 0.93;
    b += hglow * 0.88;

    for (var i = 1u; i < TRAIL_PTS; i = i + 1u) {
        let cur = trail[i];
        let proj = vec2<f32>(cur.x * cy - cur.y * sy, cur.z - 25.0);
        let d = dist_to_segment(p, prev_proj, proj);
        if (d < 1.8) {
            let age = 1.0 - f32(i) / f32(TRAIL_PTS);
            let glow = exp(-d * 2.3) * (0.14 + age * 0.86) * 0.42;
            let sens = clamp((cur.w + 18.0) / 36.0, 0.0, 1.0);
            r += glow * mix(0.31, 0.91, sens);
            g += glow * mix(0.82, 0.78, sens);
            b += glow * mix(0.77, 0.51, sens);
        }
        prev_proj = proj;
    }

    pixels[gid.y * w + gid.x] = pack_rgba(r, g, b);
}
"""
        + FULLSCREEN_BLIT_WGSL
    )


VISUAL_SPECS = [
    {
        "id": "ad_gradient_landscape",
        "key": "sdf",
        "label": "Exact-AD Gradient Landscape",
        "desc": "C\u221e smooth-min CSG field shaded via analytical exact-AD normals \u2207f(x, y) emitted directly from Eshkol to WGSL.",
        "hint": "Move or drag across the canvas to steer the analytical attractor orb.",
        "esk_file": "ad_gradient_landscape.esk",
        "wgsl_file": "ad_gradient_landscape.wgsl",
        "builder": build_ad_shader,
        "params": [
            {"key": "beta", "label": "Blend \u03b2", "min": 2.5, "max": 12.0, "step": 0.25, "value": 5.5},
            {"key": "speed", "label": "Morph Speed", "min": 0.0, "max": 2.0, "step": 0.05, "value": 0.85},
            {"key": "contours", "label": "Isoline Freq", "min": 6, "max": 26, "step": 1, "value": 14},
        ],
    },
    {
        "id": "orbital_nbody",
        "key": "orbital",
        "label": "Symplectic Orbital Flow",
        "desc": "Energy-conserving Velocity-Verlet orbits in a binary gravitational potential using exact-AD conservative forces \u2212\u2207V(x, y).",
        "hint": "Click or drag anywhere to launch new symplectic orbits around the binary primaries.",
        "esk_file": "orbital_nbody.esk",
        "wgsl_file": "orbital_nbody.wgsl",
        "builder": build_orbital_shader,
        "params": [
            {"key": "mu", "label": "Mass Ratio \u03bc", "min": 0.1, "max": 0.9, "step": 0.02, "value": 0.36},
            {"key": "dt", "label": "Step Size \u0394t", "min": 0.008, "max": 0.04, "step": 0.002, "value": 0.018},
            {"key": "sep", "label": "Binary Sep s", "min": 0.35, "max": 1.35, "step": 0.05, "value": 0.85},
        ],
    },
    {
        "id": "wave_interference",
        "key": "wave",
        "label": "Wave Interference Field",
        "desc": "Coherent 3-source damped 2D wave interference u(x, y, t) with exact-AD spatial gradient crest lighting.",
        "hint": "Move or drag across the field to steer the third coherent wave emitter.",
        "esk_file": "wave_interference.esk",
        "wgsl_file": "wave_interference.wgsl",
        "builder": build_wave_shader,
        "params": [
            {"key": "freq", "label": "Frequency \u03c9", "min": 6.0, "max": 24.0, "step": 0.5, "value": 14.0},
            {"key": "damp", "label": "Damping \u03b3", "min": 0.05, "max": 1.4, "step": 0.05, "value": 0.42},
            {"key": "speed", "label": "Phase Speed", "min": 0.2, "max": 2.4, "step": 0.1, "value": 1.0},
        ],
    },
    {
        "id": "lorenz_attractor",
        "key": "lorenz",
        "label": "Lorenz Strange Attractor",
        "desc": "Chaotic 3D Lorenz flow integrated via RK4 on the GPU from Eshkol-emitted WGSL with symbolic Jacobian sensitivity \u2202(dy/dt)/\u2202\u03c1.",
        "hint": "Drag horizontally to rotate the 3D phase portrait.",
        "esk_file": "lorenz_attractor.esk",
        "wgsl_file": "lorenz_attractor.wgsl",
        "builder": build_lorenz_shader,
        "params": [
            {"key": "rho", "label": "Rayleigh \u03c1", "min": 14.0, "max": 36.0, "step": 0.5, "value": 28.0},
            {"key": "sigma", "label": "Prandtl \u03c3", "min": 5.0, "max": 16.0, "step": 0.5, "value": 10.0},
            {"key": "beta", "label": "Aspect \u03b2", "min": 1.0, "max": 4.0, "step": 0.1, "value": 2.67},
        ],
    },
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify committed WGSL and manifest match regenerated output.",
    )
    args = parser.parse_args(argv)

    SHADERS_DIR.mkdir(parents=True, exist_ok=True)
    generated_files: dict[Path, str] = {}
    manifest_entries: list[dict] = []

    with tempfile.TemporaryDirectory(prefix="eshkol_wgsl_emit_") as td:
        emitter = EshkolWgslEmitter(Path(td))
        for spec in VISUAL_SPECS:
            esk_path = VISUALS_DIR / spec["esk_file"]
            esk_src = esk_path.read_text(encoding="utf-8")
            esk_sha = sha256_text(esk_src)
            wgsl_src = spec["builder"](emitter, esk_src, esk_sha)
            wgsl_sha = sha256_text(wgsl_src)
            wgsl_path = SHADERS_DIR / spec["wgsl_file"]
            generated_files[wgsl_path] = wgsl_src
            manifest_entries.append(
                {
                    "id": spec["id"],
                    "key": spec["key"],
                    "label": spec["label"],
                    "desc": spec["desc"],
                    "hint": spec["hint"],
                    "esk_path": f"site/src/visuals/{spec['esk_file']}",
                    "wgsl_path": f"shaders/{spec['wgsl_file']}",
                    "esk_sha256": esk_sha,
                    "wgsl_sha256": wgsl_sha,
                    "params": spec["params"],
                    "esk_source": esk_src,
                    "wgsl_source": wgsl_src,
                }
            )

    manifest_obj = {
        "schema": "eshkol.visual_studio.v1",
        "emitter": "lib/backend/vm_wgsl_emitter.c + lib/backend/gpu_law_emitter.c",
        "generator": "python3 site/scripts/build_visual_shaders.py",
        "visuals": manifest_entries,
    }
    manifest_text = json.dumps(manifest_obj, indent=2) + "\n"
    generated_files[MANIFEST_PATH] = manifest_text

    if args.check:
        mismatches = []
        for path, expected in generated_files.items():
            if not path.exists() or path.read_text(encoding="utf-8") != expected:
                mismatches.append(str(path.relative_to(ROOT)))
        if mismatches:
            print(
                "FAIL: stale visual shader artifacts: " + ", ".join(mismatches),
                file=sys.stderr,
            )
            return 1
        print(
            f"PASS: {len(VISUAL_SPECS)} Eshkol -> WGSL visual shader(s) and manifest are up to date"
        )
        return 0

    for path, content in generated_files.items():
        path.write_text(content, encoding="utf-8")
    for entry in manifest_entries:
        print(
            f"EMITTED {entry['wgsl_path']} "
            f"(esk={entry['esk_sha256'][:12]} wgsl={entry['wgsl_sha256'][:12]})"
        )
    print(f"WROTE {MANIFEST_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
