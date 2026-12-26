#!/usr/bin/env python3
"""vm_parity_audit.py — codegen-vs-VM surface parity ratchet (adversarial P5).

Eshkol has two executable surfaces:

  * the NATIVE codegen surface — every builtin name and special-form op the
    LLVM backend (lib/backend/llvm_codegen.cpp) knows how to compile, plus
    the AST op enum (eshkol_op_t in inc/eshkol/eshkol.h);
  * the VM surface — every name the bytecode VM can resolve: the standalone
    driver's BUILTINS[] first-class native table (lib/backend/eshkol_vm.c),
    the VM compiler's inline special-form dispatch (lib/backend/vm_compiler.c
    + lib/backend/vm_parser.c `is_sym(head, ...)` / `strcmp(head->symbol,...)`),
    and the Scheme prelude compiled into every VM
    (lib/backend/vm_prelude_source.h), plus the canonical stdlib dependency
    closure loaded by the desktop VM before user source.  vm_native.c /
    vm_tensor_ops.c /
    vm_logic.c implement numeric fids only — every NAME binding to those fids
    flows through the tables above, so names are the honest VM surface.

The ratchet: every symbol on the codegen surface must be either

  1. present on the VM surface (parity holds), or
  2. covered by an explicit row in tests/vm_parity/PARITY.tsv with status
     `native-only-justified` (a conscious waiver) or `gap` (an acknowledged,
     counted hole).

Any codegen symbol absent from BOTH the VM surface and the manifest fails
the audit (exit 1).  Adding a language feature therefore forces a decision:
teach the VM, or write a justified manifest row.

Also enforced:
  * a manifest row claiming `vm-supported` for a plain builtin name that the
    VM surface does NOT contain fails (stale/false claim);
  * `native-only-justified` and `gap` rows must carry a non-empty
    justification;
  * manifest rows for symbols that vanished from the codegen surface are
    reported as warnings (stale rows; tidy when convenient).

Extraction is regex-on-actual-table-shapes, verified against the tables as
of 2026-07; each extractor asserts a sane minimum count so silent format
drift breaks the audit loudly instead of quietly extracting nothing.

Usage:
  scripts/vm_parity_audit.py                 # audit (exit 0/1)
  scripts/vm_parity_audit.py --require-full-support  # release: zero gaps and zero waivers
  scripts/vm_parity_audit.py --dump-codegen  # print codegen surface
  scripts/vm_parity_audit.py --dump-vm       # print VM surface
  scripts/vm_parity_audit.py --seed          # print a fresh TSV skeleton
"""

import glob
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(REPO, "tests", "vm_parity", "PARITY.tsv")

CODEGEN_CPP = os.path.join(REPO, "lib", "backend", "llvm_codegen.cpp")
CODEGEN_GLOB = os.path.join(REPO, "lib", "backend", "llvm_codegen*.cpp")
AST_HEADER = os.path.join(REPO, "inc", "eshkol", "eshkol.h")
VM_DRIVER = os.path.join(REPO, "lib", "backend", "eshkol_vm.c")
VM_COMPILER = os.path.join(REPO, "lib", "backend", "vm_compiler.c")
VM_COMPILER_FORMS = os.path.join(REPO, "lib", "backend", "vm_compiler_forms.c")
VM_PARSER = os.path.join(REPO, "lib", "backend", "vm_parser.c")
VM_PRELUDE = os.path.join(REPO, "lib", "backend", "vm_prelude_source.h")

VALID_STATUSES = ("vm-supported", "native-only-justified", "gap")

# Names matched by `func_name == "..."` that are compiler-internal control
# strings, not user-facing builtins.  Keep TIGHT — when in doubt, leave the
# name in and let the manifest carry a row for it.
CODEGEN_NAME_DENYLIST = {
    "main",  # entry-point sentinel comparisons, not a callable builtin
    # Parser-generated parameterize plumbing.  The VM lowers parameterize
    # directly to native IDs 702/705 and never exposes these LLVM-only helper
    # spellings to Scheme code.
    "__eshkol_parameter_convert",
    "__eshkol_parameter_push",
    "__eshkol_parameter_pop",
    # The parser lowers delay and delay-force to these thunk constructors.
    "%make-lazy-promise",
    "%make-lazy-promise-force",
}

# Alternate spellings that dispatch to the exact same codegen path as another
# name in this file (`if (func_name == "X" || func_name == "Y") ...`) are one
# construct, not two, so the alias is folded into its canonical name below
# rather than requiring its own PARITY.tsv row. Mirrors
# scripts/gen_language_surface.py's ALIASES (kept in sync by hand; both are
# tiny maps of the same handful of dispatch aliases). Keyed alias ->
# canonical.
CODEGEN_ALIASES = {
    "dataloader-has-next": "dataloader-has-next?",
}


def read(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def die(msg):
    sys.stderr.write("vm_parity_audit: %s\n" % msg)
    sys.exit(2)


# ── codegen surface ──────────────────────────────────────────────────────

def extract_op_enum():
    """ESHKOL_*_OP members of eshkol_op_t in inc/eshkol/eshkol.h -> op:NAME."""
    src = read(AST_HEADER)
    m = re.search(
        r"typedef enum \{\s*ESHKOL_INVALID_OP,(.*?)\}\s*eshkol_op_t\s*;",
        src, re.S)
    if not m:
        die("op-enum shape changed in %s (typedef enum { ESHKOL_INVALID_OP "
            "... } eshkol_op_t; not found) — update extract_op_enum()" %
            AST_HEADER)
    names = re.findall(r"\bESHKOL_([A-Z0-9_]+)_OP\b", m.group(1))
    ops = {"op:" + n for n in names}
    if len(ops) < 80:
        die("op-enum extraction found only %d ops (expected 80+) — "
            "format drift?" % len(ops))
    return ops


def extract_codegen_builtins():
    """Builtin names the LLVM backend dispatches on across all llvm_codegen*.cpp TUs."""
    codegen_paths = sorted(glob.glob(CODEGEN_GLOB))
    if not codegen_paths:
        codegen_paths = [CODEGEN_CPP]
    src = "\n".join(read(p) for p in codegen_paths)
    names = set()

    # 1. direct call dispatch:  func_name == "car"
    names.update(re.findall(r'func_name\s*==\s*"([^"]+)"', src))

    # 1b. O(1) hash-table dispatch maps: k*Dispatch = { {"name", ...}, ... };
    for body in re.findall(
            r"static\s+const\s+std::unordered_map<std::string_view,[^>]+>\s+k\w*Dispatch\s*=\s*\{(.*?)\n\s*\};",
            src, re.S):
        names.update(re.findall(r'\{\s*"([^"]+)"\s*,', body))

    # 2. return-type registry:  function_return_types["car"] = ...
    names.update(re.findall(r'function_return_types\["([^"]+)"\]', src))

    # 3. math-builtin first-class sets:
    #    static const std::set<std::string> math_builtins = { "exp", ... };
    for body in re.findall(
            r"std::set<std::string>\s+math_builtins\s*=\s*\{(.*?)\};",
            src, re.S):
        names.update(re.findall(r'"([^"]+)"', body))

    names = {n for n in names if n and n not in CODEGEN_NAME_DENYLIST}
    for alias, canonical in CODEGEN_ALIASES.items():
        if alias in names:
            if canonical not in names:
                die("alias %r names canonical %r, which is not on the "
                    "codegen surface" % (alias, canonical))
            names.discard(alias)
    if len(names) < 300:
        die("codegen builtin extraction found only %d names (expected 300+) "
            "— dispatch shape drift in %s?" % (len(names), CODEGEN_CPP))
    return names


# ── VM surface ───────────────────────────────────────────────────────────

def extract_vm_builtins_table():
    """{"name", fid, arity} rows of BUILTINS[] in eshkol_vm.c."""
    src = read(VM_DRIVER)
    m = re.search(
        r"static const BuiltinDef BUILTINS\[\]\s*=\s*\{(.*?)\n\};",
        src, re.S)
    if not m:
        die("BUILTINS[] table not found in %s — update "
            "extract_vm_builtins_table()" % VM_DRIVER)
    names = set(re.findall(
        r'\{\s*"([^"]+)"\s*,\s*(?:\d+|VM_NATIVE_[A-Z0-9_]+)\s*,\s*\d+\s*(?:,\s*-?\d+\s*)*\}',
        m.group(1)))
    if len(names) < 200:
        die("BUILTINS[] extraction found only %d names (expected 200+)" %
            len(names))
    return names


def extract_vm_compiler_dispatch():
    """Special forms / inline builtins the VM compiler matches by name."""
    names = set()
    for path in (VM_COMPILER, VM_COMPILER_FORMS, VM_PARSER):
        if not os.path.exists(path):
            continue
        src = read(path)
        names.update(re.findall(r'is_sym\([^,()]*,\s*"([^"]+)"\s*\)', src))
        names.update(re.findall(
            r'strcmp\([^,()]*->symbol,\s*"([^"]+)"\s*\)\s*==\s*0', src))
        names.update(re.findall(
            r'strcmp\([^,()]*symbol,\s*"([^"]+)"\s*\)\s*==\s*0', src))
    # '#t' / '#f' / '.' literals and pure syntax markers are not builtins
    names -= {"#t", "#f", ".", "...", "_", "else", "=>",
              "unquote", "unquote-splicing"}
    if len(names) < 80:
        die("VM compiler dispatch extraction found only %d names "
            "(expected 80+)" % len(names))
    return names


def extract_vm_prelude_defines():
    """(define (name ...) / (define name ...) in the VM Scheme prelude."""
    src = read(VM_PRELUDE)
    # The prelude is a C string: each line is "...\n".  Concatenate literals.
    chunks = re.findall(r'"((?:[^"\\]|\\.)*)"', src)
    text = "".join(chunks).replace("\\n", "\n").replace('\\"', '"')
    names = set(re.findall(r"\(define\s+\(([^\s()]+)", text))
    names.update(re.findall(r"\(define\s+([^\s()]+)\s", text))
    if len(names) < 20:
        die("prelude extraction found only %d defines (expected 20+)" %
            len(names))
    return names


def extract_vm_stdlib_defines():
    """Scheme names loaded by the desktop VM's always-available stdlib.

    The desktop compiler loads ``lib/stdlib.esk`` before user source, and
    follows its dotted ``require`` edges through the canonical library tree.
    Keep this extractor on the same dependency closure so the structural
    audit describes the runtime surface rather than only the embedded string
    prelude.  Filesystem loading is deliberately excluded from the WASM
    prelude path; its smaller surface remains represented by the existing
    source-header extractor.
    """
    names = set()
    pending = ["stdlib"]
    seen = set()
    while pending:
        mod_name = pending.pop()
        if mod_name in seen or mod_name == "scheme":
            continue
        seen.add(mod_name)
        path = os.path.join(REPO, "lib", *mod_name.split(".")) + ".esk"
        if not os.path.exists(path):
            continue
        src = read(path)
        names.update(re.findall(r"^\(define\s+\(([^\s()]+)", src, re.M))
        names.update(re.findall(r"^\(define\s+([^\s()]+)\s", src, re.M))
        for required in re.findall(r"^\(require\s+([^\s()]+)", src, re.M):
            pending.append(required)
    return names


def vm_surface():
    return (extract_vm_builtins_table()
            | extract_vm_compiler_dispatch()
            | extract_vm_prelude_defines()
            | extract_vm_stdlib_defines())


def codegen_surface():
    return extract_codegen_builtins() | extract_op_enum()


_SCHEME_SURFACE = None


def scheme_surface():
    """Top-level names defined in the Scheme stdlib (lib/**.esk).

    This audit's RATCHET is deliberately still driven by codegen_surface()
    alone — requiring a manifest row for all ~1700 Scheme-level defines at
    once would fail the build on a backlog nobody has triaged.  But a
    manifest row for a Scheme-level name is LEGITIMATE, not stale: `assq`
    lives in lib/core/list/search.esk, resolves natively, aborts the VM, and
    is recorded here as a justified `gap`.  Without this set, that honest
    row was reported as "no longer on the codegen surface".

    The execution-backed ratchet over this surface lives in
    scripts/run_surface_parity.py, which probes both engines rather than
    scraping source text.
    """
    global _SCHEME_SURFACE
    if _SCHEME_SURFACE is not None:
        return _SCHEME_SURFACE
    names = set()
    lib = os.path.join(REPO, "lib")
    for dirpath, _dirs, files in os.walk(lib):
        for fn in files:
            if not fn.endswith(".esk"):
                continue
            try:
                src = read(os.path.join(dirpath, fn))
            except SystemExit:
                continue
            for m in re.finditer(r"^\(define\s+\(([^\s()]+)", src, re.M):
                names.add(m.group(1))
            for m in re.finditer(r"^\(define\s+([^\s()]+)\s", src, re.M):
                names.add(m.group(1))
    _SCHEME_SURFACE = names
    return names


# ── manifest ─────────────────────────────────────────────────────────────

def load_manifest():
    if not os.path.exists(MANIFEST):
        die("manifest missing: %s (run --seed to generate a skeleton)" %
            MANIFEST)
    rows = {}
    with open(MANIFEST, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                die("%s:%d: expected name<TAB>status[<TAB>justification]" %
                    (MANIFEST, ln))
            name, status = parts[0].strip(), parts[1].strip()
            just = parts[2].strip() if len(parts) > 2 else ""
            if status not in VALID_STATUSES:
                die("%s:%d: bad status %r (want %s)" %
                    (MANIFEST, ln, status, "|".join(VALID_STATUSES)))
            if name in rows:
                die("%s:%d: duplicate row for %r" % (MANIFEST, ln, name))
            rows[name] = (status, just)
    return rows


# ── modes ────────────────────────────────────────────────────────────────

def seed(cg, vm):
    print("# tests/vm_parity/PARITY.tsv — VM parity manifest (seed skeleton)")
    print("# name\tstatus\tjustification")
    for name in sorted(cg):
        status = "vm-supported" if name in vm else "gap"
        print("%s\t%s\t%s" % (name, status,
                              "" if status == "vm-supported"
                              else "TODO: classify"))


def audit(cg, vm, max_gaps=None, require_full_support=False):
    manifest = load_manifest()
    failures, warnings = [], []

    unratcheted = sorted(n for n in cg if n not in vm and n not in manifest)
    for n in unratcheted:
        failures.append(
            "RATCHET %s: on the codegen surface but absent from both the VM "
            "surface and tests/vm_parity/PARITY.tsv — add VM support or a "
            "justified manifest row" % n)

    for name, (status, just) in sorted(manifest.items()):
        if status == "vm-supported" and not name.startswith("op:") \
                and name not in vm:
            failures.append(
                "STALE-CLAIM %s: manifest says vm-supported but the VM "
                "surface does not contain it" % name)
        if status in ("native-only-justified", "gap") and not just:
            failures.append(
                "UNJUSTIFIED %s: status %s requires a justification" %
                (name, status))
        if name not in cg and name not in scheme_surface():
            warnings.append(
                "stale-row %s: on neither the codegen surface nor the "
                "Scheme stdlib" % name)

    n_sup = sum(1 for s, _ in manifest.values() if s == "vm-supported")
    n_just = sum(1 for s, _ in manifest.values()
                 if s == "native-only-justified")
    n_gap = sum(1 for s, _ in manifest.values() if s == "gap")
    auto = sorted(n for n in cg if n in vm and n not in manifest)
    if require_full_support:
        max_gaps = 0
        for name, (status, _) in sorted(manifest.items()):
            if status == "native-only-justified":
                failures.append("FULL-PARITY %s: a native-only waiver is still open" % name)
    if max_gaps is not None and n_gap > max_gaps:
        failures.append(
            "GAP-CEILING %d gap row(s) exceed --max-gaps %d (ADR-0064 ratchet)" %
            (n_gap, max_gaps))

    print("vm_parity_audit: codegen surface = %d symbols "
          "(%d builtins + %d ops)" %
          (len(cg), len([n for n in cg if not n.startswith("op:")]),
           len([n for n in cg if n.startswith("op:")])))
    print("vm_parity_audit: VM surface      = %d names" % len(vm))
    print("vm_parity_audit: manifest rows   = %d "
          "(vm-supported=%d native-only-justified=%d gap=%d)" %
          (len(manifest), n_sup, n_just, n_gap))
    print("vm_parity_audit: auto-parity (in both surfaces, no manifest row "
          "needed) = %d" % len(auto))

    for w in warnings:
        print("vm_parity_audit: WARN %s" % w)
    for f in failures:
        print("vm_parity_audit: FAIL %s" % f)
    if failures:
        print("vm_parity_audit: %d failure(s) — the parity ratchet is "
              "violated" % len(failures))
        return 1
    print("vm_parity_audit: OK — every codegen symbol is VM-supported or "
          "consciously waived")
    return 0


def main(argv):
    cg, vm = codegen_surface(), vm_surface()
    if "--dump-codegen" in argv:
        for n in sorted(cg):
            print("%s\t%s" % (n, "vm" if n in vm else "-"))
        return 0
    if "--dump-vm" in argv:
        for n in sorted(vm):
            print(n)
        return 0
    if "--seed" in argv:
        seed(cg, vm)
        return 0
    max_gaps = None
    for i, a in enumerate(argv):
        if a == "--max-gaps" and i + 1 < len(argv):
            max_gaps = int(argv[i + 1])
        elif a.startswith("--max-gaps="):
            max_gaps = int(a.split("=", 1)[1])
    return audit(cg, vm, max_gaps=max_gaps,
                 require_full_support="--require-full-support" in argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
