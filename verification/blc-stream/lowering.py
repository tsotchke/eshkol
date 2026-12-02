"""Statements and proof hints for the eager lowering of the stream filters.

Parses the packed files into Lean terms and writes weak-head derivations for
the kernel to check. Everything produced here is an untrusted hint: a wrong
derivation is rejected by Lean, never accepted.
"""
from functools import lru_cache
import hashlib
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
# Fixed inputs: SHA-256 and term length in bits. The compact filters are the
# files p.blc8, q.blc8 and pq.blc8 already checked by the replay.
FILES = {
    "compact-p": ("ed8a5bfb86582b0ce06726a11534ef53697921df4c35c07cc02e6287c7fc164b", 1225),
    "compact-q": ("3fa485559aa1d64851c2dbb691b99b3e42aaac58bfbfb6498c4449aa4d6550c1", 1000),
    "compact-let": ("9fb4b7082119e16723d16dc1ff095b101ba44cc063afabbc7dc8d174a696bdca", 467),
    "compact-loop": ("60952bc34a315f86b2c17674b7f8c5021e44320a5b938d6b8e0a6f48531442e6", 369),
    "compact-deferred": ("2080da06681662b23b5840892086eaaa61445b9cf72af50226089fc52375c174", 369),
    "compact-scoped": ("30da61f85882968b8f6b4f3a93f337ed92e49293e36357fa938db9c3aa85c9b0", 861),
    "compact-pq": ("f1cbc74c5c0a8e5c2e6ec420c6171bd47457fed7c804bfbce49c854f7fee7f42", 2233),
    "eager-p": ("d1e14e1f2119b3966895aca52965bc1eb522985581f1d80edd45236431601515", 1748),
    "eager-q": ("ba25c4ccc5092c9b552b0b1c186afdafbcebf4b6193277521a6e0cc1111cfad3", 1536),
    "eager-let": ("0add00b9772bc7e632d49aa6b2183a2923e4d557be4f8dcf7db145d6800f8d68", 778),
    "eager-loop": ("202d54074d1af0c538f92428a2f271a354c8e58f630363d5b486da1e5ff9b281", 395),
    "eager-deferred": ("30ae4160b914aedf8b4153975fed56c977472148edd66e80220df7d2220c6569", 404),
    "eager-scoped": ("20193f5a70f21669bbb3f0d8cfba084814d8694daead467d43e9e8bb7bac7d30", 956),
    "eager-pq": ("19cdea3b8b7e73ab6ff7d0d98eb258900921de18fb379e8d2367f6c8e51a3462", 3292),
}
CORE = ["Quot.sound", "propext"]
CLASSICAL = ["Classical.choice", "Quot.sound", "propext"]
# The axiom report is pinned per theorem. Any difference fails the replay.
AXIOMS = {
    "StreamStrict.eager_return": CORE,
    "StreamStrict.eager_demand": CORE,
    "StreamStrict.eager_divergence": CORE,
    "StreamStrict.erase_observation_iff": CORE,
    "StreamStrict.delay_creation": ["propext"],
    "StrictArtifacts.compact_let_open": ["propext"],
    "StrictArtifacts.compact_disagrees": CLASSICAL,
    "StrictArtifacts.compact_let_closed": ["propext"],
    "StrictArtifacts.compact_loop_open": ["propext"],
    "StrictArtifacts.compact_loop_closed": ["propext"],
    "StrictArtifacts.compact_deferred_open": ["propext"],
    "StrictArtifacts.compact_deferred_closed": ["propext"],
    "StrictArtifacts.compact_scoped_open": ["propext"],
    "StrictArtifacts.compact_scoped_closed": ["propext"],
    "StrictArtifacts.compact_pq_open": ["propext"],
    "StrictArtifacts.compact_pq_closed": ["propext"],
    "StrictArtifacts.eager_let_open": ["propext"],
    "StrictArtifacts.eager_let_closed": ["propext"],
    "StrictArtifacts.eager_let_resumed": ["propext"],
    "StrictArtifacts.loop_forever": CORE,
    "StrictArtifacts.loop_correspondence": CLASSICAL,
    "StrictArtifacts.eager_deferred_open": ["propext"],
    "StrictArtifacts.eager_deferred_closed": ["propext"],
    "StrictArtifacts.eager_scoped_open": ["propext"],
    "StrictArtifacts.eager_scoped_closed": ["propext"],
    "StrictArtifacts.eager_pq_open": ["propext"],
    "StrictArtifacts.eager_pq_closed": ["propext"],
    "StrictArtifacts.strict_let_contract": CLASSICAL,
    "Eager.pCorrect": CLASSICAL,
    "Eager.qCorrect": CLASSICAL,
    "Eager.pqCorrect": CLASSICAL,
    "Eager.clients": CLASSICAL,
    "Eager.separatedClients": CLASSICAL,
    "Eager.compactAgreement": CLASSICAL,
    "EagerFiles.eager_p_decode": CLASSICAL,
    "EagerFiles.eager_q_decode": CLASSICAL,
    "EagerFiles.eager_pq_decode": CLASSICAL,
    "EagerFiles.linked": CLASSICAL,
}


def listing(items):
    return "[" + ",".join(items) + "]"


class Certificates:
    """Hash-cons syntax, closures and weak-head derivations. All are untrusted hints."""

    def __init__(self):
        self.lines = []
        self.terms = {}
        self.codes = {}
        self.count = 0

    def declare(self, prefix, typ, body, proof=False):
        self.count += 1
        name = prefix + str(self.count)
        kind = "theorem" if proof else "def"
        self.lines.append(f"{kind} {name} : {typ} := {body}")
        return name

    @lru_cache(None)
    def term(self, op, *args):
        t = self.declare("t", "Term", f".{op} " + " ".join(map(str, args)))
        self.terms[t] = (op, args)
        return t

    def parse(self, data):
        bits = "".join(f"{b:08b}" for b in data)

        def read(i):
            if bits[i] == "1":
                end = bits.index("0", i)
                return self.term("var", end - i - 1), end + 1
            child, end = read(i + 2)
            if bits[i+1] == "0":
                return self.term("lam", child), end
            arg, end = read(end)
            return self.term("app", child, arg), end

        return read(0)[0]

    @lru_cache(None)
    def code(self, t, env=()):
        c = self.declare("c", "C", f".code {t} {listing(env)}")
        self.codes[c] = (t, env)
        return c

    @lru_cache(None)
    def tag(self, k):
        return self.declare("k", "C", f".tag .{k}")

    @staticmethod
    def head_type(v):
        kind, name, args = v
        return f"(.{kind} {name} {listing(args)})"

    @lru_cache(None)
    def head(self, c):
        if c not in self.codes:
            tag = next(k for k in ("need","cell","nil","one","zero") if c == self.tag(k))
            v = ("neutral", "." + tag, ())
            rule = ".tag"
        else:
            t, env = self.codes[c]
            op, args = self.terms[t]
            if op == "lam":
                v = ("fn", args[0], env)
                rule = ".lam"
            elif op == "var":
                v, proof = self.head(env[args[0]])
                rule = ".var rfl " + proof
            else:
                (kind, key, fields), fn = self.head(self.code(args[0], env))
                arg = self.code(args[1], env)
                if kind == "fn":
                    v, body = self.head(self.code(key, (arg,) + fields))
                    rule = f".appFn {fn} {body}"
                else:
                    v = ("neutral", key, fields + (arg,))
                    rule = ".appNeutral " + fn
        return v, self.declare("w", f"Wh {c} {self.head_type(v)}", rule, True)

    @lru_cache(None)
    def look(self, c, args):
        v, proof = self.head(c)
        steps = []
        for arg in args:
            kind, key, fields = v
            if kind == "fn":
                v, body = self.head(self.code(key, (arg,) + fields))
                steps.append(".fn " + body)
            else:
                v = ("neutral", key, fields + (arg,))
                steps.append(".neutral")
        kind, key, fields = v
        if kind != "neutral":
            raise ValueError("Observer reached a bare lambda")
        spine = ".nil"
        for step in reversed(steps):
            spine = f"({step} {spine})"
        return key, fields, self.declare("l", f"Look {c} {listing(args)} {key} {listing(fields)}",
                                        f"⟨_,{proof},{spine}⟩", True)

    def setup_wire(self):
        v = lambda i: self.term("var", i)
        lam = lambda b: self.term("lam", b)
        app = lambda f,a: self.term("app", f, a)
        self.yes = self.code(lam(lam(v(1))))
        self.no = self.code(lam(lam(v(0))))
        self.pair = lam(app(app(v(0), v(1)), v(2)))
        handler = self.code(lam(lam(lam(app(app(v(3), v(2)), v(1))))), (self.tag("cell"),))
        self.list_args = (handler, self.tag("nil"))
        self.bit_args = (self.tag("zero"), self.tag("one"))

    @lru_cache(None)
    def byte(self, b):
        result = self.no
        for i in range(8):
            bit = self.no if (b >> i) & 1 else self.yes
            result = self.code(self.pair, (bit, result))
        return result

    def octet(self, c, n, acc):
        tag, fields, view = self.look(c, self.list_args)
        if n == 0:
            if tag != ".nil" or fields:
                raise ValueError("Malformed octet terminator")
            return acc, f"(.nil {view})"
        h, t = fields
        bit, rest, test = self.look(h, self.bit_args)
        if tag != ".cell" or rest or bit not in (".zero",".one"):
            raise ValueError("Malformed octet")
        b, proof = self.octet(t, n-1, 2*acc + (bit == ".one"))
        return b, f"({bit} {view} {test} {proof})"

    def next(self, c, i):
        tag, fields, view = self.look(c, self.list_args)
        if tag == ".need":
            return ".read", f"(.demand {view})"
        if tag == ".nil" and not fields:
            return ".done", f"(.stop {view})"
        h, t = fields
        if i:
            reply, proof = self.next(t, i-1)
            return reply, f"(.skip {view} {proof})"
        b, proof = self.octet(h, 8, 0)
        return f"(.write {b})", f"(.emit {view} {proof})"


class Symbolic(Certificates):
    """Build ordinary open Lean derivations with an arbitrary head and tail."""

    def declare(self, prefix, typ, body, proof=False):
        key = super().declare("s" + prefix, typ, body, proof)
        binders = []
        expr = typ + " " + body
        for name, kind in (
            ("byteHead", "C"),
            ("nextHead", "C"),
            ("rest", "C"),
            ("value", "HeadValue"),
            ("witness", "Wh byteHead value"),
        ):
            if name in expr or (name in ("value", "byteHead") and "witness" in expr):
                binders.append((name, kind))
        if not binders:
            return key
        params = " ".join(f"({name} : {kind})" for name, kind in binders)
        self.lines[-1] = self.lines[-1].replace(
            key + " :", key + " " + params + " :", 1
        )
        return "(" + " ".join([key, *(name for name, _ in binders)]) + ")"

    def head(self, c):
        if c == "byteHead":
            return ("neutral", ".symbolic", ()), "witness"
        return super().head(c)

    @staticmethod
    def head_type(v):
        if v == ("neutral", ".symbolic", ()):
            return "value"
        return Certificates.head_type(v)


def symbolic_probe(data):
    g = Symbolic()
    g.setup_wire()
    t = g.parse(data)

    def push(head, tail):
        return g.code(g.pair, (head, tail))

    # Certify the wire-byte construction once, with an arbitrary remaining
    # suffix. Only the finite eight-bit arithmetic identity uses enumeration.
    for label, bit, update in (("zero", g.yes, "a*2"), ("one", g.no, "a*2+1")):
        cell = push(bit, "byteHead")
        _, (head, tail), cell_view = g.look(cell, g.list_args)
        tag, _, bit_view = g.look(head, g.bit_args)
        assert tag == "." + label
        _, forwarded = g.head(tail)
        g.lines.extend(
            [
                f"theorem wire_{label} (byteHead : C) (h : Octet n ({update}) byteHead r) : "
                f"Octet (n+1) a (pair {('yes' if label == 'zero' else 'no')} byteHead) r :=",
                f"  .{label} {cell_view} {bit_view} (forward_octet (fun value witness => {forwarded}) h)",
            ]
        )
    _, _, empty = g.look(g.no, g.list_args)
    g.lines.extend(
        [
            "def bitClosures (bs : List Char) := bs.foldr (fun bit tail => pair (if bit == '0' then yes else no) tail) no",
            "theorem bits_decode (bs : List Char) (a : UInt8) : Octet bs.length a (bitClosures bs) (.write (foldByte bs a)) := by",
            "  induction bs generalizing a with",
            f"  | nil => exact .nil {empty}",
            "  | cons bit bs ih =>",
            "    by_cases z : bit = '0'",
            "    · simpa [bitClosures, foldByte, z] using wire_zero (bitClosures bs) (ih (a*2))",
            "    · simpa [bitClosures, foldByte, z] using wire_one (bitClosures bs) (ih (a*2+1))",
            "theorem wire_decodes (b : UInt8) : Octet 8 0 (wireByte b) (.write b) := by",
            "  have h := bits_decode (Verificatum.Link.byteBits b) 0",
            "  rw [fold_byte] at h",
            "  simpa [wireByte, bitClosures, Verificatum.Link.byteBits] using h",
        ]
    )
    for label, tail, tail_expr, params in [
        ("pending", g.tag("need"), "(.tag .need)", ""),
        ("eof", g.no, "no", ""),
        (
            "cell",
            push("nextHead", "rest"),
            "(pair nextHead rest)",
            " (nextHead rest : C)",
        ),
    ]:
        cell = push("byteHead", tail)
        subject = g.code(g.term("app", t, g.term("var", 0)), (cell,))
        tag, fields, view = g.look(subject, g.list_args)
        cfg = f"(.code (.app eager_let (.var 0)) [pair byteHead {tail_expr}])"
        if label == "pending":
            assert tag == ".need"
            g.lines.append(
                f"theorem arbitrary_head_waits (byteHead : C) (i : Nat) : Next i {cfg} .read := .demand {view}"
            )
        else:
            assert tag == ".cell"
            _, forwarded = g.head(fields[0])
            tag, remaining, stop = g.look(fields[1], g.list_args)
            assert tag == ".nil" and not remaining
            g.lines.extend(
                [
                    f"theorem forwards_{label} (byteHead : C){params} (h : Octet 8 0 byteHead r) : Next 0 {cfg} r :=",
                    f"  .emit {view} (forward_octet (fun value witness => {forwarded}) h)",
                    f"theorem finishes_{label} (byteHead : C){params} (i : Nat) : Next (i+1) {cfg} .done :=",
                    f"  .skip {view} (.stop {stop})",
                ]
            )
    for label, source, flag, reply in [
        ("pending", g.tag("need"), "false", ".read"),
        ("empty", g.no, "true", ".done"),
    ]:
        code = g.code(g.term("app", t, g.term("var", 0)), (source,))
        result, proof = g.next(code, 0)
        assert result == reply
        g.lines.append(
            f"theorem no_byte_{label} (i : Nat) : Next i (subject eager_let [] {flag}) {reply} := {proof}"
        )
    g.lines.extend(
        [
            "theorem strict_let_contract (bs : List UInt8) (eof : Bool) (i : Nat) :",
            "    CorrespondsAt (Source.entry (Source.inputCut bs eof)) (subject eager_let bs eof) i :=",
            "  probe_correct (t:=eager_let) ⟨no_byte_pending, no_byte_empty,",
            "    fun b => arbitrary_head_waits (wireByte b),",
            "    fun b => forwards_eof _ (wire_decodes b), fun b => finishes_eof (wireByte b),",
            "    fun b c rest eof => forwards_cell _ (wireByte c) (inputList rest eof) (wire_decodes b),",
            "    fun b c rest eof => finishes_cell (wireByte b) (wireByte c) (inputList rest eof)⟩ bs eof i",
        ]
    )
    return g.lines


def loop_hint(machine, term):
    # Search for an exact repeated term in left-spine beta reduction. The
    # generated theorem checks the prefix and nonempty period with Lean's beta.
    @lru_cache(None)
    def substitute(t, depth, arg):
        op, xs = machine.terms[t]
        if op == "var":
            (i,) = xs
            if i < depth:
                return t
            if i == depth:
                return shift(arg, 0, depth)
            return machine.term("var", i - 1)
        if op == "lam":
            return machine.term(op, substitute(xs[0], depth + 1, arg))
        return machine.term(op, *(substitute(x, depth, arg) for x in xs))

    @lru_cache(None)
    def shift(t, cut, delta):
        op, xs = machine.terms[t]
        if op == "var":
            return machine.term(op, xs[0] + delta if xs[0] >= cut else xs[0])
        if op == "lam":
            return machine.term(op, shift(xs[0], cut + 1, delta))
        return machine.term(op, *(shift(x, cut, delta) for x in xs))

    def step(t):
        op, xs = machine.terms[t]
        if op != "app":
            raise ValueError("Divergence candidate reached a head value")
        f, a = xs
        fn, children = machine.terms[f]
        if fn == "lam":
            return substitute(children[0], 0, a)
        return machine.term("app", step(f), a)

    nil = machine.term("lam", machine.term("lam", machine.term("var", 0)))
    start = t = machine.term("app", term, nil)
    seen = {}
    while t not in seen:
        if len(seen) >= 500:
            raise ValueError("No cycle within the hint search")
        seen[t] = len(seen)
        t = step(t)
    return start, t, seen[t], len(seen) - seen[t]


def code_module(files):
    terms = Certificates()

    def read(name):
        data = files["eager-" + name]
        term = terms.parse(data)
        terms.lines.extend(
            [
                f"def {name} : Term := {term}",
                f"theorem {name}Bytes : Verificatum.Link.encodeBytes {name} = {list(data)} := rfl",
            ]
        )
        return term

    def child(t, path):
        for slot in path:
            t = terms.terms[t][1][int(slot)]
        return t

    p, q, _ = [read(name) for name in ("p", "q", "pq")]
    # Name the actual fixpoints and callbacks at the call sites. Every use of
    # a name below must unify with the parse tree of the enclosing artifact.
    for name, root, path in [
        ("ingress", p, "000"),
        ("egress", p, "0101"),
        ("mapFn", p, "01000001"),
        ("throughFn", q, "01000001"),
        ("normalize", p, "0100000001"),
        ("lineEnd", q, "0100000001"),
    ]:
        terms.lines.append(f"def {name} := {child(root, path)}")

    def context(node, holes):
        if node in holes:
            return holes[node]
        op, args = terms.terms[node]
        if op == "var":
            return node
        children = [context(arg, holes) for arg in args]
        if children == list(args):
            return node
        return f"(.{op} {' '.join(children)})"

    shell = context(
        p, {child(p, "01000001"): "stage", child(p, "0100000001"): "callback"}
    )
    callback = child(q, "0100000001")
    site = context(callback, {child(callback, "001"): "eq"})
    terms.lines.extend(
        [
            f"def wrapped (stage callback : Term) : Term := {shell}",
            f"def withEquality (eq : Term) : Term := {site}",
        ]
    )
    terms.lines.extend(
        [
            "theorem pWrapped : p = wrapped mapFn normalize := rfl",
            "theorem qWrapped : q = wrapped throughFn lineEnd := rfl",
        ]
    )
    terms.lines.extend(["theorem linkedBytes : pq = Verificatum.Link.link p q := rfl"])
    return "\n".join(
        [
            "import Filters",
            "open Verificatum.Lazy",
            "set_option maxRecDepth 64000",
            "namespace EagerCode",
            *terms.lines,
            "end EagerCode",
            "",
        ]
    )


def read_files():
    files = {}
    for name, (digest, _) in FILES.items():
        stem = name[8:] if name in ("compact-p", "compact-q", "compact-pq") else name
        data = (HERE / f"{stem}.blc8").read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"{stem}.blc8 differs from the reviewed file")
        files[name] = data
    return files


def subject(hints, t, data, eof):
    stream = hints.no if eof else hints.tag("need")
    for b in reversed(data):
        stream = hints.code(hints.pair, (hints.byte(b), stream))
    return hints.code(hints.term("app", t, hints.term("var", 0)), (stream,))


def strict_evidence(files):
    """First replies of every probe in both lowerings, and the general contract."""
    hints = Certificates()
    hints.setup_wire()
    lines, theorems = hints.lines, []
    for name, data in files.items():
        t = hints.parse(data)
        identifier = name.replace("-", "_")
        lines.extend([
            f"def {identifier} := {t}",
            f"example : Verificatum.Link.encodeBytes {identifier} = {list(data)} := rfl",
            f"example : (Verificatum.Syntax.wire {identifier}).length = {FILES[name][1]} := rfl",
        ])
        mode, kind = name.split("-")
        if name == "eager-loop":
            _, cycle, before, period = loop_hint(hints, t)
            lines.extend([
                "theorem loop_forever : ∀ fuel, ∃ v, "
                "advance fuel (.app eager_loop (.lam (.lam (.var 0)))) = some v :=",
                f"  cycle_diverges (m:={before}) (k:={period - 1}) (u:={cycle}) rfl rfl",
                "theorem loop_correspondence (n m : Nat) : "
                "Source.observe n Source.loopStart = none ∧ "
                "(∃ v, advance m (.app eager_loop (.lam (.lam (.var 0)))) = some v) :=",
                "  ⟨Source.loop_never_returns n, loop_forever m⟩",
            ])
            theorems += ["loop_forever", "loop_correspondence"]
            continue
        if kind in ("p", "q"):
            continue
        usual = ".done" if kind == "loop" else "(.write 65)"
        cases = [("open", b"A", False, ".read" if name == "eager-let" else usual),
                 ("closed", b"A", True, usual)]
        if name == "eager-let":
            cases.append(("resumed", b"AB", False, usual))
        for label, bs, eof, expected in cases:
            reply, proof = hints.next(subject(hints, t, bs, eof), 0)
            if reply != expected:
                raise ValueError(f"{name} {label}: hint search found {reply}")
            theorem = f"{identifier}_{label}"
            target = f"(subject {identifier} {list(bs)} {str(eof).lower()})"
            lines.append(f"theorem {theorem} : Next 0 {target} {reply} := {proof}")
            theorems.append(theorem)
            if name == "compact-let" and label == "open":
                lines.extend([
                    "theorem compact_disagrees : "
                    f"¬ CorrespondsAt (Source.singletonProbe 65 .pending) {target} :=",
                    f"  fun h => by cases ({theorem}.unique "
                    "((h .read).mp ⟨_,Source.source_demand 65⟩))",
                ])
                theorems.append("compact_disagrees")
    lines = lines + symbolic_probe(files["eager-let"])
    theorems.append("strict_let_contract")
    return lines, ["StrictArtifacts." + name for name in theorems]


def eager_files(files):
    """The three eager files decode to the terms the all-prefix theorems are about."""
    lines = ["import Eager", "namespace EagerFiles",
             "open Verificatum.Link Eager Verificatum.Syntax",
             "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000"]
    for key in ("eager-p", "eager-q", "eager-pq"):
        n, term = key.replace("-", "_"), "EagerCode." + key[6:]
        lines += [
            f"def {n} : List UInt8 := {list(files[key])}",
            f"theorem {n}_bytes : {n} = encodeBytes {term} := rfl",
            f"theorem {n}_bits : (wire {term}).length = {FILES[key][1]} := rfl",
            f"theorem {n}_decode : artifact (unpackBytes {n}) = some {term} := by",
            f"  rw [{n}_bytes, unpack_encode, packedRoundTrip (show inScope 0 {term} by rfl)]",
        ]
    lines += ["theorem linked : linkBytes eager_p eager_q = some eager_pq := by",
              "  rw [eager_p_bytes, eager_q_bytes, eager_pq_bytes]",
              "  exact linkBytes_correct (by rfl) (by rfl)",
              "end EagerFiles"]
    return "\n".join(lines) + "\n"


def check(lean, work, build, run, must_reject, fail):
    """Build the eager-lowering proofs in `work`, which already holds the stream modules."""
    import shutil
    try:
        files = read_files()
        lines, theorems = strict_evidence(files)
    except ValueError as problem:
        fail(str(problem))
    for module in ("Strict",):
        shutil.copyfile(HERE / f"{module}.lean", work / f"{module}.lean")
        build(lean, work, module)
    # Split only at whole declarations so that no module is too large to check.
    blocks, block = [], []
    for line in lines:
        if len(block) >= 500 and line.startswith(("theorem ", "def ")):
            blocks.append(block)
            block = []
        block.append(line)
    blocks.append(block)
    last = "Strict"
    for i, block in enumerate(blocks):
        module = f"StrictEvidence{i}"
        (work / f"{module}.lean").write_text("\n".join([
            f"import {last}", "open Verificatum.Lazy StreamLink StreamStrict",
            "set_option maxRecDepth 64000", "set_option maxHeartbeats 12000000",
            "namespace StrictArtifacts", *block, "end StrictArtifacts", ""]))
        build(lean, work, module)
        last = module
    print(f"Lean accepted the strictness evidence: {len(lines)} checked declarations "
          f"for {len(files)} packed files.", flush=True)

    (work / "EagerCode.lean").write_text(code_module(files))
    build(lean, work, "EagerCode")
    shutil.copyfile(HERE / "Eager.lean", work / "Eager.lean")
    build(lean, work, "Eager")
    (work / "EagerFiles.lean").write_text(eager_files(files))
    build(lean, work, "EagerFiles")
    print("Lean accepted the all-prefix correspondence of the eager filters.", flush=True)

    names = (["StreamStrict." + n for n in ("eager_return", "eager_demand", "eager_divergence",
                                            "erase_observation_iff", "delay_creation")]
             + theorems
             + ["Eager." + n for n in ("pCorrect", "qCorrect", "pqCorrect", "clients",
                                       "separatedClients", "compactAgreement")]
             + ["EagerFiles." + n for n in ("eager_p_decode", "eager_q_decode",
                                            "eager_pq_decode", "linked")])
    (work / "EagerAxioms.lean").write_text("\n".join(
        [f"import {last}", "import EagerFiles"] + [f"#print axioms {n}" for n in names]) + "\n")
    done = run(lean, ["EagerAxioms.lean"], work)
    if done.returncode:
        fail(f"axiom report failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    text = " ".join(done.stdout.split())
    report = {}
    for name in names:
        full = re.escape(name)
        if re.search(rf"'{full}' does not depend on any axioms", text):
            report[name] = []
            continue
        found = re.search(rf"'{full}' depends on axioms: \[([^\]]*)\]", text)
        if not found:
            fail(f"no axiom report for {name}")
        report[name] = sorted(a.strip() for a in found.group(1).split(","))
    for name, axioms in report.items():
        print(f"{name}: {', '.join(axioms) if axioms else 'no axioms'}")
    if report != AXIOMS:
        fail("axiom reports differ from the reviewed ones: "
             f"{sorted(n for n in set(report) | set(AXIOMS) if report.get(n) != AXIOMS.get(n))}")

    # Each altered statement is false. The kernel must refuse it.
    head = (f"import {last}\nimport EagerFiles\nimport Artifacts\n"
            "open Verificatum.Lazy StreamLink StreamStrict\n"
            "set_option maxRecDepth 64000\nset_option maxHeartbeats 12000000\n")
    # The true counterparts must be accepted, so a refusal below is about the claim.
    (work / "True.lean").write_text(
        head + "example : Next 0 (subject StrictArtifacts.compact_let [65] false) (.write 65) :=\n"
        "  StrictArtifacts.compact_let_open\n"
        "example : Next 0 (subject StrictArtifacts.eager_let [65] false) .read :=\n"
        "  StrictArtifacts.eager_let_open\n"
        "example : EagerFiles.eager_q ≠ qFile := by decide\n"
        "example : (Verificatum.Syntax.wire EagerCode.pq).length = "
        f"{FILES['eager-pq'][1]} := rfl\n")
    done = run(lean, ["True.lean"], work)
    if done.returncode:
        fail(f"Lean refused the true counterparts:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    must_reject(lean, work, "the compact probe's reply as a request for input", head +
                "example : Next 0 (subject StrictArtifacts.compact_let [65] false) .read :=\n"
                "  StrictArtifacts.compact_let_open\n")
    must_reject(lean, work, "the eager probe emitting before its second cell", head +
                "example : Next 0 (subject StrictArtifacts.eager_let [65] false) (.write 65) :=\n"
                "  StrictArtifacts.eager_let_open\n")
    changed = bytearray(files["eager-let"])
    changed[40] ^= 1
    must_reject(lean, work, "a changed bit in the eager probe", head +
                "example : Verificatum.Link.encodeBytes StrictArtifacts.eager_let = "
                f"{list(changed)} := rfl\n")
    must_reject(lean, work, "the eager and compact line filters as one file", head +
                "example : EagerFiles.eager_q = qFile := by decide\n")
    must_reject(lean, work, "eager linked filters one bit shorter", head +
                "example : (Verificatum.Syntax.wire EagerCode.pq).length = "
                f"{FILES['eager-pq'][1] - 1} := rfl\n")
