"""Named module sources for the binding-resolution proofs.

Reads the Eshkol sources of the two filters and of the library modules they
require, and states in Lean what the reference resolver must conclude about
them. This reader and its surface desugaring are outside the kernel theorems.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"
LIB = HERE.parents[1] / "lib"
IDENT = re.compile(r"[A-Za-z%=+*/<>!?_-][A-Za-z0-9%=+*/<>!?_.-]*\Z")
MODULE = re.compile(r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\Z")
# The example module sources are fixed inputs. The library modules are read from
# this checkout; the kernel decides whether they still yield the packed files.
SOURCE_SHA256 = {
    "record0.esk": "5010c6cfc0eb2ef4f28218ae1bf18006828871099da5818585a080270bbab61e",
    "p.esk": "df03089315d9a20ac451ec9bc48c9c2b337c08d5da533a785843fd90487051f0",
    "q.esk": "6b6beca541297655ac42b4be9eb4a1567d6dade88a86d6308e2dbd460c0de6b9",
    "prefix.esk": "aa46fa226747f6f5344d4e4ad8e4504d98186f0754daa8bf8d13f656949f4324",
}
# Digest of Q packed after the imported predicate application is changed,
# recorded from a build by the external source-to-BLC8 compiler.
CHANGED_Q_SHA256 = "5b69180c8419ceaf977590a28634f62264a6231ee75cd84eea9cbd20d45ca1a2"


def forms(path):
    tokens = iter(re.findall(r";[^\n]*|[()']|[^\s();']+", path.read_text()))
    tokens = (t for t in tokens if not t.startswith(";"))

    def read(token):
        if token == "(":
            xs = []
            for t in tokens:
                if t == ")":
                    return xs
                xs.append(read(t))
            raise ValueError(f"unclosed form in {path.name}")
        if token == "'":
            return ["quote", read(next(tokens))]
        if token == ")" or any(c in token for c in '#:"`|\\,'):
            raise ValueError(f"unsupported reader token {token!r}")
        return token

    return [read(t) for t in tokens]


def string(value):
    return json.dumps(value, ensure_ascii=False)


def names(xs):
    return "[" + ", ".join(map(string, xs)) + "]"


def ident(x):
    return isinstance(x, str) and IDENT.fullmatch(x)


def params(xs):
    return isinstance(xs, list) and xs and all(map(ident, xs)) and len(set(xs)) == len(xs)


def named(e):
    if isinstance(e, str):
        if e.isdecimal() and int(e) < 256:
            return f"(.lit (.byte {int(e)}))"
        return f"(.ref {string(e)})" if ident(e) else ".opaque"
    if e == ["quote", []]:
        return "(.lit .empty)"
    if not e:
        return ".opaque"
    op, *args = e
    if op == "if" and len(args) == 3:
        return "(.branch " + " ".join(map(named, args)) + ")"
    if op == "delay" and len(args) == 1:
        return f"(.delay {named(args[0])})"
    if op == "lambda" and len(args) == 2 and params(args[0]):
        body = named(args[1])
        for name in reversed(args[0]):
            body = f"(.bind .lam {string(name)} {body})"
        return body
    if op == "let" and len(args) == 2 and isinstance(args[0], list):
        bindings, body = args
        if (len(bindings) == 1 and isinstance(bindings[0], list)
                and len(bindings[0]) == 2 and ident(bindings[0][0])):
            x, v = bindings[0]
            return f"(.let1 {string(x)} {named(v)} {named(body)})"
        return ".opaque"
    if len(e) < 2 or (isinstance(op, str) and op in (
            "if", "delay", "lambda", "let", "quote", "define", "cond", "set!", "begin")):
        return ".opaque"
    expr = named(op)
    for arg in args:
        expr = f"(.app {expr} {named(arg)})"
    return expr


def read_unit(path):
    imports, exports, definitions = [], [], []
    for form in forms(path):
        if not isinstance(form, list) or len(form) < 1:
            raise ValueError("bad module form")
        op, *args = form
        if op == "require" and all(isinstance(x, str) and MODULE.fullmatch(x) for x in args):
            imports.extend(args)
        elif op == "provide" and all(map(ident, args)):
            exports.extend(args)
        elif op == "define" and args:
            header, *body = args
            name = header[0] if isinstance(header, list) and header else header
            if not ident(name):
                raise ValueError("unsupported definition name")
            expr = ".opaque"
            if len(body) == 1:
                if isinstance(header, str):
                    # Only empty, octet and lambda initializers are admitted.
                    value = body[0]
                    if (value == ["quote", []]
                            or isinstance(value, list) and value and value[0] == "lambda"
                            or isinstance(value, str) and value.isdecimal() and int(value) < 256):
                        expr = named(value)
                    else:
                        raise ValueError("unsupported top-level initializer")
                elif params(header[1:]):
                    expr = f"(function {string(name)} {names(header[1:])} {named(body[0])})"
            definitions.append(f"({string(name)}, {expr})")
        else:
            raise ValueError(f"unsupported module form in {path.name}: {op}")
    return imports, exports, definitions


def world(sources, declaration):
    """Load the filter modules and everything they require, in dependency order."""
    units, loaded, loading = [], {}, set()

    def visit(name):
        if name in loading:
            raise ValueError("cyclic require")
        if name in loaded:
            return
        path = Path(*name.split(".")).with_suffix(".esk")
        src = next((p for root in (sources, LIB) if (p := root / path).is_file()), None)
        if src is None:
            raise ValueError(f"missing module {name}")
        loading.add(name)
        imports, exports, defs = read_unit(src)
        for dep in imports:
            visit(dep)
        loading.remove(name)
        loaded[name] = hashlib.sha256(src.read_bytes()).hexdigest()
        units.append(f"⟨{string(name)}, {names(imports)}, {names(exports)}, [{', '.join(defs)}]⟩")

    visit("p")
    visit("q")
    visit("record0")
    return f"def {declaration} : World := [\n" + ",\n".join(units) + "]\n", loaded


def statements(work):
    """Lean source stating every claim about the named modules, and their digests."""
    for name, digest in SOURCE_SHA256.items():
        if hashlib.sha256((SOURCES / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"sources/{name} differs from the reviewed file")
    source, digests = world(SOURCES, "modules")
    lines = ["import Resolution", "import Artifacts",
             "open ModuleResolution StreamCore Verificatum.Link",
             "set_option maxRecDepth 50000", "set_option maxHeartbeats 12000000", source]
    for module, export, transform, law, dependencies in (
            ("p", "map-cr", "DelayedStream.mapCut StreamLink.cr", "pCorrect",
             [("core.streams", "stream-map"), ("p", "normalize-cr")]),
            ("q", "first-line", "DelayedStream.throughCut StreamLink.lf", "qCorrect",
             [("prefix", "prefix-through"), ("q", "line-end?")]),
            ("record0", "first-nul-record", "DelayedStream.throughCut (· == 0)", "record0Correct",
             [("prefix", "prefix-through"), ("record0", "nul-byte?")])):
        call = f'entry modules "{module}" "{export}" 48'
        lines.extend([
            f"theorem {module}FromModules : ∃ g, {call} = some g ∧",
            f"    artifact (unpackBytes {module}File) = some (compileEntry (expand g [])) ∧",
            f"    StreamCorrect ({transform}) (compileEntry (expand g [])) := by",
            f"  let g := ({call}).get (by decide)",
            "  refine ⟨g, rfl, ?_, ?_⟩",
            f"  · change artifact (unpackBytes {module}File) = some {module}",
            f"    rw [{module}Bytes, unpack_encode, packedRoundTrip {module}Closed]",
            f"  · exact Residual.Normalizer.{law}"])
        edges = [("core.streams", name) for name in
                 ("stream-null?", "stream-null", "stream-cons", "stream-car", "stream-cdr")]
        edges += dependencies
        expected = "[" + ", ".join(f"({string(m)}, {string(x)})" for m, x in edges) + "]"
        lines.extend([f"theorem {module}Dependencies : ∃ g, {call} = some g ∧",
                      f"    g.globals.eraseDups.Perm {expected} := by",
                      f"  refine ⟨({call}).get (by decide), rfl, ?_⟩",
                      "  decide"])

    # Altered copies of the real sources. Each is resolved again from its text.
    src = work / "sources"
    src.mkdir()
    for name in SOURCE_SHA256:
        shutil.copyfile(SOURCES / name, src / name)
    prefix, qfile = src / "prefix.esk", src / "q.esk"
    original, q_source = prefix.read_text(), qfile.read_text()

    def once(text, old, new):
        if text.count(old) < 1:
            raise ValueError(f"source site changed: {old}")
        return text.replace(old, new)

    prefix.write_text(once(original, "prefix-through", "through-renamed"))
    stale, _ = world(src, "stale")
    qfile.write_text(once(q_source, "prefix-through", "through-renamed"))
    renamed, _ = world(src, "renamed")
    prefix.write_text(once(original, "(stop? head)", "(= head 0)"))
    qfile.write_text(q_source)
    changed, _ = world(src, "changed")
    qfile.write_text(once(q_source, "(require prefix)",
                          "(require (rename prefix prefix-through through))"))
    try:
        read_unit(qfile)
    except ValueError:
        pass
    else:
        raise ValueError("the reader accepted an import alias")

    lines.extend([
        stale, renamed, changed,
        'def qEntry (w : World) := entry w "q" "first-line" 48',
        "theorem staleRefused : qEntry stale = none := by decide",
        'theorem missingTransitive : qEntry (modules.filter (·.name != "core.list.transform"))'
        " = none := by decide",
        "theorem renamePreservesCode : ∃ g h, qEntry modules = some g ∧ qEntry renamed = some h ∧",
        "    g ≠ h ∧ compileEntry (expand g []) = compileEntry (expand h []) := by",
        "  refine ⟨(qEntry modules).get (by decide), (qEntry renamed).get (by decide),"
        " rfl, rfl, ?_, rfl⟩",
        "  decide",
        "def changedBytes : List UInt8 :=",
        "  encodeBytes (compileEntry (expand ((qEntry changed).get (by decide)) []))",
        "theorem changedImportedCode : ∃ g, qEntry changed = some g ∧",
        "    encodeBytes (compileEntry (expand g [])) = changedBytes ∧ changedBytes ≠ qFile := by",
        "  refine ⟨(qEntry changed).get (by decide), rfl, rfl, ?_⟩",
        "  decide"])
    return "\n".join(lines) + "\n", digests
