#!/usr/bin/env python3
"""Compile Eshkol Visual Studio kernels (site/src/visuals/*.esk) to WebGPU WGSL
using Eshkol's zero-LLVM C99 symbolic AD & WGSL module emitter
(lib/backend/vm_wgsl_emitter.c + lib/backend/gpu_law_emitter.c).

Zero inline WGSL templates live in this script: every shader module is emitted
directly by `eshkol_emit_visual_wgsl_from_esk` in C99 from pure `.esk` sources.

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
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VISUALS_DIR = ROOT / "site" / "src" / "visuals"
SHADERS_DIR = ROOT / "site" / "static" / "shaders"
MANIFEST_PATH = SHADERS_DIR / "visuals_manifest.json"


class EshkolWgslBuf(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_size_t),
        ("cap", ctypes.c_size_t),
        ("oom", ctypes.c_int),
    ]


class EshkolWgslModuleEmitter:
    """Thin ctypes bridge to Eshkol's C99 full-module WGSL emitter."""

    def __init__(self, build_dir: Path) -> None:
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        lib_path = build_dir / f"libeshkol_wgsl_emitter{ext}"
        cmd = [
            os.environ.get("CC", "cc"),
            "-std=c99",
            "-O2",
            "-Wall",
            "-Wextra",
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

        lib.eshkol_wgsl_buf_init.argtypes = [ctypes.POINTER(EshkolWgslBuf)]
        lib.eshkol_wgsl_buf_init.restype = None

        lib.eshkol_wgsl_buf_free.argtypes = [ctypes.POINTER(EshkolWgslBuf)]
        lib.eshkol_wgsl_buf_free.restype = None

        lib.eshkol_emit_visual_wgsl_from_esk.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(EshkolWgslBuf),
        ]
        lib.eshkol_emit_visual_wgsl_from_esk.restype = ctypes.c_int

        self.lib = lib

    def emit_visual(self, visual_id: str, esk_src: str, esk_rel: str, esk_sha: str) -> str:
        buf = EshkolWgslBuf()
        self.lib.eshkol_wgsl_buf_init(ctypes.byref(buf))
        try:
            st = self.lib.eshkol_emit_visual_wgsl_from_esk(
                visual_id.encode("utf-8"),
                esk_src.encode("utf-8"),
                esk_rel.encode("utf-8"),
                esk_sha.encode("utf-8"),
                ctypes.byref(buf),
            )
            if st != 0 or buf.oom or not buf.data:
                raise RuntimeError(
                    f"eshkol_emit_visual_wgsl_from_esk failed for {visual_id} (status={st}, oom={buf.oom})"
                )
            return ctypes.string_at(buf.data, buf.len).decode("utf-8")
        finally:
            self.lib.eshkol_wgsl_buf_free(ctypes.byref(buf))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


VISUAL_SPECS = [
    {
        "id": "ad_gradient_landscape",
        "key": "sdf",
        "label": "Exact-AD Gradient Landscape",
        "desc": "C\u221e smooth-min CSG field shaded via analytical exact-AD normals \u2207f(x, y) emitted directly from Eshkol to WGSL.",
        "hint": "Click or drag to pin the analytical attractor orb (double-click to reset).",
        "esk_file": "ad_gradient_landscape.esk",
        "wgsl_file": "ad_gradient_landscape.wgsl",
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
        "hint": "Click or drag to pin the third coherent wave emitter (double-click to reset).",
        "esk_file": "wave_interference.esk",
        "wgsl_file": "wave_interference.wgsl",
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
        "hint": "Click or drag horizontally to pin the 3D phase portrait yaw (double-click to reset).",
        "esk_file": "lorenz_attractor.esk",
        "wgsl_file": "lorenz_attractor.wgsl",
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

    build_dir = ROOT / "site" / "scripts" / ".wgsl_emitter_build"
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    try:
        emitter = EshkolWgslModuleEmitter(build_dir)
        for spec in VISUAL_SPECS:
            esk_rel = f"site/src/visuals/{spec['esk_file']}"
            esk_path = VISUALS_DIR / spec["esk_file"]
            esk_src = esk_path.read_text(encoding="utf-8")
            esk_sha = sha256_text(esk_src)
            wgsl_src = emitter.emit_visual(spec["id"], esk_src, esk_rel, esk_sha)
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
                    "esk_path": esk_rel,
                    "wgsl_path": f"shaders/{spec['wgsl_file']}",
                    "esk_sha256": esk_sha,
                    "wgsl_sha256": wgsl_sha,
                    "params": spec["params"],
                    "esk_source": esk_src,
                    "wgsl_source": wgsl_src,
                }
            )
    finally:
        shutil.rmtree(build_dir, ignore_errors=True)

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
