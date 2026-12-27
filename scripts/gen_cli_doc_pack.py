#!/usr/bin/env python3
"""Generate the zero-drift embedded CLI/REPL language documentation pack.

Single-source-of-truth federation:
- Mechanical facts (names, kinds, arity, min_arity, backends, AST op, categories,
  stdlib module provenance) come EXCLUSIVELY from `tests/coverage/language_surface.json`
  (itself generated from `lib/backend/eshkol_vm.c`, `lib/backend/llvm_codegen.cpp`,
  `lib/frontend/parser.cpp`, and `lib/*.esk`).
- Curated signatures, prose descriptions, and examples are overlaid from
  `lib/repl/repl_utils.h` (without overriding mechanical facts).
- Curated language specification chapters (`--spec <topic>`) are embedded for
  offline AI coding agents and Eshkol's own introspective tooling.

Usage:
  python3 scripts/gen_cli_doc_pack.py            # regenerate inc/eshkol/core/embedded_doc_pack.h
  python3 scripts/gen_cli_doc_pack.py --check    # fail non-zero if header is stale
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SURFACE_PATH = ROOT / "tests" / "coverage" / "language_surface.json"
REPL_UTILS_PATH = ROOT / "lib" / "repl" / "repl_utils.h"
OUT_PATH = ROOT / "inc" / "eshkol" / "core" / "embedded_doc_pack.h"

SPEC_TOPICS: list[tuple[str, str, str]] = [
    (
        "syntax",
        "Core S-Expression Syntax & Special Forms",
        "Eshkol is an R7RS-compatible Scheme dialect with static gradual HoTT types, "
        "ownership/region memory management (OALR), first-class automatic differentiation, "
        "and native tensors.\n"
        "- Definitions: (define x 42), (define (f x y) (+ x y)), variadic (define (f x . rest) ...)\n"
        "- Lambdas & closures: (lambda (x y) (+ x y)), (lambda (x . rest) ...), typed (lambda ((x : Float64)) -> Float64 ...)\n"
        "- Bindings: let, let*, letrec, letrec*, named-let (let loop ((i 0)) ...)\n"
        "- Pattern matching: (match expr ((pat body ...) ...)) with optional #:when guards; "
        "calling a lexically shadowed `match` with non-list args falls back to a procedure call\n"
        "- Quoted symbols: `->` and `:` are valid symbols inside quote/quasiquote (`'(a -> b)`)\n"
        "- Macros: define-syntax with R7RS syntax-rules; expansion failures and budget overflows are fatal\n"
        "- Comments: `;` line comments, `#| ... |#` nested block comments, `#;` datum comments.",
    ),
    (
        "types",
        "Gradual HoTT, Dependent, Refinement & Linear Type System",
        "Eshkol uses gradual typing by default (unannotated bindings are dynamic `Value`) and "
        "enforces static contracts under `--strict-types` and `--strict-resources`.\n"
        "- Primitive types: Int64, Float64, Number, Boolean, String, Char, Symbol, Null, Value, Never\n"
        "- Compound types: Pair<A,B>, List<T>, Vector<T>, Tensor<T>, (-> A B), (Pi (x : A) B), (Sigma (x : A) B)\n"
        "- Type aliases: (define-type Name TypeExpr); ascriptions: (the Type Expr)\n"
        "- Refinements: (Refine (x : Int64) (> x 0)) checked via the built-in DPLL(T)+simplex SMT solver\n"
        "- Linear types: Qubit, Handle, Stream, qreg<n>, qregion — use-exactly-once (no-cloning) enforced "
        "across native, standalone VM, and WASM\n"
        "- Invalid/unresolved types fail closed in `compatibility`, `castable`, and `join`.",
    ),
    (
        "oalr",
        "Ownership-Aware Lexical Regions (OALR) & Memory ABI v2",
        "Eshkol has NO tracing garbage collector. Memory is managed deterministically via "
        "Ownership-Aware Lexical Regions (OALR) and Object Memory ABI v2 (32-byte headers).\n"
        "- Lexical regions: (with-region (name size-hint) body ...) allocates inside a scoped arena "
        "and promotes escaping return values cleanly on exit\n"
        "- Ownership forms: (owned expr), (move var), (borrow val body ...), (shared expr), (weak-ref expr)\n"
        "- Shadowing: user-defined `(move ...)` procedures shadow the ownership form in both direct and `apply` calls\n"
        "- Safety: ownership flag updates check arena residency so `.rodata` string literals and C++ futures are never mutated; "
        "nested `(borrow v (borrow v ...))` preserves outer borrow protection\n"
        "- Inspect active ABI via `eshkol-run --abi-fingerprint`.",
    ),
    (
        "ad",
        "Automatic Differentiation (Forward, Reverse, Symbolic, Taylor)",
        "Eshkol provides built-in multi-mode automatic differentiation as first-class language forms:\n"
        "- Forward mode: (derivative f) or (derivative f x) using 8-jet hyper-dual numbers (up to 3 nested forward levels, "
        "with full 3rd derivatives for all 20 transcendentals including sin/cos/tan/exp/log/sqrt/tanh/sigmoid)\n"
        "- Reverse mode: (gradient f) or (gradient f point) or (gradient f x y ...) over an arena-allocated AD tape "
        "with automatic stale-adjoint zeroing and re-entry protection\n"
        "- Vector calculus: (jacobian f point), (hessian f point), (divergence f point), (curl f point), (laplacian f point)\n"
        "- Higher-order: (derivative-n f n x) and Taylor series propagation via `taylor`\n"
        "- Symbolic differentiation: (diff expr var) on quoted S-expressions.",
    ),
    (
        "tensors",
        "N-Dimensional Tensors, Matrices & BLAS/SIMD",
        "Tensors are first-class N-dimensional arrays with shape, rank, total element count, and dtype.\n"
        "- Construction: #(1 2 3), (zeros m n), (ones m n), (arange n), (linspace a b n), (reshape t shape)\n"
        "- Operations: tensor-add, tensor-sub, tensor-mul, tensor-div, matmul, tensor-dot, transpose, "
        "tensor-sum, tensor-mean, tensor-reduce, softmax, relu, gelu, sigmoid, layer-norm\n"
        "- Mutation: (vector-set! t i val), (tensor-set! t idx val) — native widens f64 tensors to tagged slots when storing duals; "
        "VM refuses silent dual truncation\n"
        "- Dtypes: f64 (default), f32, f16, bf16, i8; CPU path uses Accelerate/OpenBLAS + SIMD.",
    ),
    (
        "gpu",
        "GPU Acceleration (Metal, CUDA, Vulkan, WebGPU) & Precision",
        "Eshkol automatically dispatches large tensor ops to GPU when element count exceeds `ESHKOL_GPU_THRESHOLD` (default 100000):\n"
        "- Backends: Apple Metal (unified memory + df64 emulation), NVIDIA CUDA (cuBLAS DGEMM/SGEMM/GemmEx f16/bf16 + Ozaki INT8), "
        "Vulkan compute, and browser WebGPU\n"
        "- Completion & readback: Metal verifies `MTLCommandBufferStatusCompleted` and copies back staged buffers; "
        "CUDA propagates all `cudaStreamSynchronize`/`cudaMemcpy` errors and never writes back read-only inputs\n"
        "- Inspect active GPU/BLAS capabilities on any machine via `eshkol-run --features`.",
    ),
    (
        "numerics",
        "R7RS Exact/Inexact Numeric Tower",
        "Eshkol implements the full R7RS numeric tower with exact/inexact contagion:\n"
        "- Types: 64-bit fixnum (Int64), arbitrary-precision Bignum, exact Rational (p/q), IEEE-754 Float64, Complex (rectangular/polar)\n"
        "- Exactness: (+ 1/3 1/6) => 1/2; (* 1000000000000 1000000000000) promotes automatically to Bignum without overflow\n"
        "- Equality & comparison: `=` requires numeric operands on BOTH native and VM (non-numbers raise a catchable error)\n"
        "- Transcendentals: sin/cos/tan/exp/log/sqrt/expt accept fixnums, rationals, bignums, floats, and complex numbers consistently across native and VM.",
    ),
    (
        "logic",
        "Logic Variables, Unification & Knowledge Base Queries",
        "Eshkol has first-class logic variables (`?x`, `?name`) for unification and symbolic AI:\n"
        "- Syntax: identifiers beginning with `?` (even inside `quote`, e.g. `'?x`) are parsed as logic variables\n"
        "- Predicates: ALWAYS use `(logic-var? x)` to test for logic variables (agrees across Native JIT, Standalone VM, and WASM). "
        "Note that `(symbol? '?x)` is `#f` on Native JIT because logic variables are a distinct runtime type\n"
        "- Builtins: make-fact, make-kb, kb-assert!, kb-query, unify, walk, subst, make-factor-graph, fg-infer!.",
    ),
    (
        "modules",
        "Modules, Require/Provide & Standard Library",
        "Eshkol organizes reusable code into hierarchical modules resolved via `ESHKOL_PATH` and `lib/`:\n"
        "- Importing: (require core.json core.strings) or (import (scheme base))\n"
        "- Exporting: (provide fn1 fn2 ...)\n"
        "- Precompiled stdlib: `stdlib.o` (AOT) and `stdlib.bc` (REPL/JIT) ship with an ABI & identity fingerprint; "
        "use `-n` / `--no-stdlib` for minimal standalone programs\n"
        "- Failure handling: missing files, parse errors in required modules, and macro failures all abort compilation fail-closed.",
    ),
    (
        "vm-parity",
        "Three-Engine Execution Model (Native AOT/JIT, Standalone VM, WASM)",
        "Eshkol code runs across three execution engines:\n"
        "1. Native LLVM AOT (`eshkol-run file.esk -o bin`) & ORC JIT (`eshkol-run -r file.esk` / `eshkol-run -e '...'` / `eshkol-repl`)\n"
        "2. Standalone Bytecode VM (`eshkol-run -B file.esk` -> `.eskb`, executed by `eshkol-vm`)\n"
        "3. WebAssembly (`eshkol-run --wasm file.esk` or browser VM REPL at eshkol.ai)\n"
        "- Parity guarantees: `--doc <name>` reports exact backend availability (`native_llvm`, `vm`, `stdlib`) for every symbol; "
        "linear, dependent, and refinement checks run through the shared AST bridge on native/VM and fail closed on WASM.",
    ),
]


def parse_repl_utils_docs(path: Path) -> dict[str, tuple[str, str, str]]:
    """Extract curated (signature, description, example) overlays from repl_utils.h."""
    overlays: dict[str, tuple[str, str, str]] = {}
    if not path.exists():
        return overlays
    text = path.read_text(encoding="utf-8")
    # Match lines like: {"+", "(+ n1 n2 ...)", "Add numbers together", "(+ 1 2 3) => 6"},
    pattern = re.compile(
        r'\{\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"\s*\}'
    )
    def _unescape(s: str) -> str:
        return (
            s.replace(r'\"', '"')
            .replace(r"\n", "\n")
            .replace(r"\t", "\t")
            .replace(r"\\", "\\")
        )

    for m in pattern.finditer(text):
        name, sig, desc, ex = (_unescape(g) for g in m.groups())
        overlays[name] = (sig, desc, ex)
    return overlays


def c_escape(s: str) -> str:
    out = []
    for b in s.encode("utf-8"):
        if b == ord("\\"):
            out.append("\\\\")
        elif b == ord('"'):
            out.append('\\"')
        elif b == ord("\n"):
            out.append("\\n")
        elif b == ord("\r"):
            out.append("\\r")
        elif b == ord("\t"):
            out.append("\\t")
        elif b < 32 or b >= 127:
            out.append(f"\\{b:03o}")
        else:
            out.append(chr(b))
    return '"' + "".join(out) + '"'


def build_entries() -> tuple[list[dict], dict]:
    surface = json.loads(SURFACE_PATH.read_text(encoding="utf-8"))
    overlays = parse_repl_utils_docs(REPL_UTILS_PATH)

    by_name: dict[str, dict] = {}

    def ensure(name: str, category: str) -> dict:
        if name not in by_name:
            by_name[name] = {
                "name": name,
                "kinds": [],
                "category": category or "misc",
                "arity": -999,
                "min_arity": -999,
                "backends": [],
                "op": "",
                "module": "",
                "signature": "",
                "description": "",
                "example": "",
            }
        return by_name[name]

    for b in surface.get("builtins", []):
        name = b["name"]
        rec = ensure(name, b.get("category", "misc"))
        if "builtin" not in rec["kinds"]:
            rec["kinds"].append("builtin")
        if b.get("arity") is not None:
            rec["arity"] = int(b["arity"])
        if b.get("min_arity") is not None:
            rec["min_arity"] = int(b["min_arity"])
        for be in b.get("backends", []):
            if be not in rec["backends"]:
                rec["backends"].append(be)

    for sf in surface.get("special_forms", []):
        name = sf["name"]
        rec = ensure(name, sf.get("category", "syntax"))
        if "special-form" not in rec["kinds"]:
            rec["kinds"].append("special-form")
        if sf.get("op"):
            rec["op"] = sf["op"]
        if not rec["backends"]:
            rec["backends"] = ["native_llvm", "vm"]

    for pr in surface.get("prelude", []):
        name = pr["name"]
        rec = ensure(name, pr.get("category", "stdlib"))
        if "stdlib" not in rec["kinds"] and not pr.get("also_builtin"):
            rec["kinds"].append("stdlib")
        elif "prelude" not in rec["kinds"] and pr.get("also_builtin"):
            rec["kinds"].append("prelude")
        for src in pr.get("sources", []):
            if src not in rec["backends"]:
                rec["backends"].append(src)
        prov = pr.get("provenance") or []
        if prov and isinstance(prov, list) and isinstance(prov[0], dict):
            mod = prov[0].get("module") or ""
            if mod and not rec["module"]:
                rec["module"] = mod

    for name, rec in by_name.items():
        if name in overlays:
            sig, desc, ex = overlays[name]
            rec["signature"] = sig
            rec["description"] = desc
            rec["example"] = ex
        else:
            # Synthesize deterministic structural signature from mechanical facts.
            ar = rec["arity"]
            min_ar = rec["min_arity"]
            if "special-form" in rec["kinds"]:
                rec["signature"] = f"({name} ...)"
            elif ar >= 0:
                if ar == 0:
                    rec["signature"] = f"({name})"
                else:
                    args = " ".join(f"arg{i+1}" for i in range(min(ar, 6)))
                    if ar > 6:
                        args += " ..."
                    rec["signature"] = f"({name} {args})"
            elif ar == -1:
                if min_ar > 0:
                    args = " ".join(f"arg{i+1}" for i in range(min(min_ar, 4)))
                    rec["signature"] = f"({name} {args} ...)"
                else:
                    rec["signature"] = f"({name} ...)"
            else:
                rec["signature"] = f"({name} ...)"

            parts = []
            if "special-form" in rec["kinds"]:
                parts.append(f"Special form ({rec['op'] or rec['category']}).")
            if "builtin" in rec["kinds"]:
                parts.append(f"Builtin in category '{rec['category']}'.")
            if rec["module"]:
                parts.append(f"Exported from module `{rec['module']}`.")
            elif "stdlib" in rec["kinds"]:
                parts.append(f"Standard library binding in category '{rec['category']}'.")
            rec["description"] = " ".join(parts)

    entries = sorted(by_name.values(), key=lambda r: r["name"])
    meta = {
        "total_entries": len(entries),
        "builtins": len(surface.get("builtins", [])),
        "special_forms": len(surface.get("special_forms", [])),
        "prelude": len(surface.get("prelude", [])),
        "curated_overlays": sum(1 for r in entries if r["name"] in overlays),
        "spec_topics": len(SPEC_TOPICS),
    }
    return entries, meta


def render_header(entries: list[dict], meta: dict) -> str:
    canonical_payload = json.dumps(
        {"entries": entries, "specs": SPEC_TOPICS},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    pack_hash = hashlib.sha256(canonical_payload).hexdigest()

    lines = [
        "// AUTO-GENERATED by scripts/gen_cli_doc_pack.py — DO NOT EDIT BY HAND.",
        "// Regenerate: python3 scripts/gen_cli_doc_pack.py",
        "// Verify:     python3 scripts/gen_cli_doc_pack.py --check",
        "#ifndef ESHKOL_CORE_EMBEDDED_DOC_PACK_H",
        "#define ESHKOL_CORE_EMBEDDED_DOC_PACK_H",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        f'#define ESHKOL_DOC_PACK_HASH "{pack_hash}"',
        f"#define ESHKOL_DOC_PACK_BUILTIN_COUNT {meta['builtins']}u",
        f"#define ESHKOL_DOC_PACK_SPECIAL_FORM_COUNT {meta['special_forms']}u",
        f"#define ESHKOL_DOC_PACK_PRELUDE_COUNT {meta['prelude']}u",
        f"#define ESHKOL_DOC_PACK_CURATED_COUNT {meta['curated_overlays']}u",
        "",
        "typedef struct eshkol_doc_entry {",
        "    const char* name;",
        "    const char* kinds;       // comma-separated: builtin,special-form,stdlib",
        "    const char* category;",
        "    int16_t arity;           // >=0 fixed, -1 variadic, -999 unspecified",
        "    int16_t min_arity;       // >=0 minimum, -999 unspecified",
        "    const char* backends;    // comma-separated: native_llvm,vm,stdlib,vm_bootstrap",
        "    const char* ast_op;      // ESHKOL_*_OP or empty",
        "    const char* module;      // stdlib module origin or empty",
        "    const char* signature;",
        "    const char* description;",
        "    const char* example;",
        "} eshkol_doc_entry_t;",
        "",
        "typedef struct eshkol_spec_topic {",
        "    const char* id;",
        "    const char* title;",
        "    const char* body;",
        "} eshkol_spec_topic_t;",
        "",
        "static const eshkol_doc_entry_t kEshkolEmbeddedDocs[] = {",
    ]

    for r in entries:
        kinds = ",".join(r["kinds"])
        backends = ",".join(r["backends"])
        lines.append(
            "    {"
            f"{c_escape(r['name'])}, "
            f"{c_escape(kinds)}, "
            f"{c_escape(r['category'])}, "
            f"{r['arity']}, {r['min_arity']}, "
            f"{c_escape(backends)}, "
            f"{c_escape(r['op'])}, "
            f"{c_escape(r['module'])}, "
            f"{c_escape(r['signature'])}, "
            f"{c_escape(r['description'])}, "
            f"{c_escape(r['example'])}"
            "},"
        )

    lines.append("};")
    lines.append(
        "static const size_t kEshkolEmbeddedDocsCount = "
        "sizeof(kEshkolEmbeddedDocs) / sizeof(kEshkolEmbeddedDocs[0]);"
    )
    lines.append("")
    lines.append("static const eshkol_spec_topic_t kEshkolEmbeddedSpecTopics[] = {")
    for tid, title, body in SPEC_TOPICS:
        lines.append(f"    {{{c_escape(tid)}, {c_escape(title)}, {c_escape(body)}}},")
    lines.append("};")
    lines.append(
        "static const size_t kEshkolEmbeddedSpecTopicsCount = "
        "sizeof(kEshkolEmbeddedSpecTopics) / sizeof(kEshkolEmbeddedSpecTopics[0]);"
    )
    lines.append("")
    lines.append("#endif // ESHKOL_CORE_EMBEDDED_DOC_PACK_H")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Verify header is up to date")
    args = ap.parse_args()

    entries, meta = build_entries()
    rendered = render_header(entries, meta)

    if args.check:
        if not OUT_PATH.exists():
            print(f"MISSING: {OUT_PATH}", file=sys.stderr)
            return 1
        existing = OUT_PATH.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"STALE: {OUT_PATH} does not match language_surface.json / repl_utils.h.\n"
                "Run: python3 scripts/gen_cli_doc_pack.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"OK: embedded CLI doc pack is fresh ({meta['total_entries']} symbols, "
            f"{meta['spec_topics']} spec topics)"
        )
        return 0

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(rendered, encoding="utf-8")
    print(
        f"Generated {OUT_PATH} ({meta['total_entries']} symbols, "
        f"{meta['curated_overlays']} curated overlays, {meta['spec_topics']} spec topics)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
