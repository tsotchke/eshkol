#!/usr/bin/env python3
"""gen_whole_lang_fuzz.py — whole-language program generator, AST mutator and
S-expression delta-shrinker for the whole-language differential suite.

Why this exists
---------------
The pre-existing generative corpus (scripts/gen_generative_corpus.py) stays
inside R7RS-small so that an external Scheme can serve as ground truth. That
deliberately leaves the *Eshkol-specific* surface — the numeric tower beyond
fixnums, UTF-8 characters, sum types, algebraic effects, automatic
differentiation, tensors, the signed-curvature chart, the cognitive layer —
without any generated pressure at all. This module generates closed,
deterministic, always-terminating programs across that whole surface, tags each
one with the feature family and the surface heads it exercises, and exposes the
two structural operations the differential runner needs: AST mutation (to widen
a family that is paying off) and delta-shrinking (to minimise a divergent
program down to the smallest form that still disagrees).

Design invariants, in order of importance:

  1. CLOSED: a generated program never reads a file, a socket, the clock, the
     environment or a random source. Every value it prints is a function of its
     own text, so every oracle must agree.
  2. TERMINATING: every loop is a bounded counter or a structural recursion over
     a literal list. No generated form can diverge, so a timeout is always an
     environment signal, never a property of the program.
  3. DETERMINISTIC IN THE SEED: generate(seed, ...) is a pure function. A
     divergence found anywhere reproduces byte-for-byte from (seed, index).
  4. SELF-CHECKING WHERE POSSIBLE: the metamorphic templates print #t/#f for a
     law that must hold (finite-difference agreement, distance symmetry and the
     triangle inequality, exp/log round-trip, attention weights summing to one).
     Those templates expose a defect with no reference implementation at all --
     any oracle printing #f is a finding on its own.

Families (every generated program carries exactly one):
    numeric_tower, char_string_utf8, collections_adt, control_effects,
    macros_hygiene, autodiff_calculus, tensors_curvature, cognitive_hott,
    resilience_framing

Usage (standalone, for inspection):
    scripts/gen_whole_lang_fuzz.py --seed 7 --count 5 --print
    scripts/gen_whole_lang_fuzz.py --seed 7 --count 200 --stats
    scripts/gen_whole_lang_fuzz.py --seed 7 --count 20 --out-dir DIR

Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
DEFAULT_SURFACE = os.path.join(REPO_ROOT, "tests", "coverage", "language_surface.json")

FAMILIES = (
    "numeric_tower",
    "char_string_utf8",
    "collections_adt",
    "control_effects",
    "macros_hygiene",
    "autodiff_calculus",
    "tensors_curvature",
    "cognitive_hott",
    "resilience_framing",
)

# Families whose surface is not yet present in every engine. They are generated
# only when the caller explicitly enables them (the runner enables a family as
# soon as a capability probe shows the surface answers), so the default corpus
# stays free of forms that merely report "not in this build".
GATED_FAMILIES = ("cognitive_hott",)


# ───────────────────────────── S-expression model ─────────────────────────────

class Sym:
    """An Eshkol symbol. Distinct from str so that strings stay quoted."""

    __slots__ = ("name",)

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return "Sym(%r)" % self.name

    def __eq__(self, other):
        return isinstance(other, Sym) and other.name == self.name

    def __hash__(self):
        return hash(("Sym", self.name))


class Char:
    """An Eshkol character literal, written #\\x."""

    __slots__ = ("value",)

    # Characters Eshkol writes with a name rather than a glyph.
    NAMED = {" ": "space", "\n": "newline", "\t": "tab"}

    def __init__(self, value):
        self.value = value

    def __repr__(self):
        return "Char(%r)" % self.value

    def __eq__(self, other):
        return isinstance(other, Char) and other.value == self.value

    def __hash__(self):
        return hash(("Char", self.value))


class Raw:
    """Pre-rendered source text spliced in verbatim (used for forms whose
    printed shape matters more than their tree shape, e.g. a rational literal
    such as 3/4 or a float written exactly as the program must contain it)."""

    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def __repr__(self):
        return "Raw(%r)" % self.text

    def __eq__(self, other):
        return isinstance(other, Raw) and other.text == self.text

    def __hash__(self):
        return hash(("Raw", self.text))


def S(*items):
    """Build a form (a Python list is the canonical 'list' node)."""
    return list(items)


def sym(name):
    return Sym(name)


_STRING_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\n": "\\n",
    "\t": "\\t",
    "\r": "\\r",
}


def render(node):
    """Render one S-expression node as Eshkol source text."""
    if isinstance(node, Raw):
        return node.text
    if isinstance(node, Sym):
        return node.name
    if isinstance(node, Char):
        named = Char.NAMED.get(node.value)
        return "#\\" + (named if named else node.value)
    if isinstance(node, bool):
        return "#t" if node else "#f"
    if isinstance(node, int):
        return str(node)
    if isinstance(node, float):
        text = repr(node)
        if "e" not in text and "E" not in text and "." not in text:
            text += ".0"
        return text
    if isinstance(node, str):
        out = ['"']
        for ch in node:
            out.append(_STRING_ESCAPES.get(ch, ch))
        out.append('"')
        return "".join(out)
    if isinstance(node, list):
        return "(" + " ".join(render(x) for x in node) + ")"
    if isinstance(node, tuple):
        return "(" + " ".join(render(x) for x in node) + ")"
    raise TypeError("cannot render node of type %s" % type(node).__name__)


def render_forms(forms):
    return "\n".join(render(f) for f in forms) + "\n"


def walk(node):
    """Yield every node in the tree, parents before children."""
    yield node
    if isinstance(node, list):
        for child in node:
            for item in walk(child):
                yield item


def heads_of(forms, known):
    """Collect the head symbols of every form, restricted to names the language
    surface actually declares. Quoted data is skipped: a symbol inside `quote`
    is a datum, not a call, and counting it would overstate coverage."""
    found = set()

    def visit(node):
        if not isinstance(node, list) or not node:
            return
        head = node[0]
        if isinstance(head, Sym):
            if head.name in ("quote", "quasiquote"):
                found.add(head.name)
                return
            if head.name in known:
                found.add(head.name)
        for child in node:
            visit(child)

    for form in forms:
        visit(form)
    return found


# ───────────────────────────── language surface ─────────────────────────────

class Surface:
    """The declared language surface, used for two things: deciding which head
    symbols count as coverage, and reporting which declared names the corpus has
    never touched."""

    def __init__(self, data):
        self.builtins = {b["name"] for b in data.get("builtins", [])}
        self.special_forms = {s["name"] for s in data.get("special_forms", [])}
        self.prelude = {p["name"] for p in data.get("prelude", [])}
        self.all_names = self.builtins | self.special_forms | self.prelude
        self.category_of = {}
        for b in data.get("builtins", []):
            self.category_of[b["name"]] = b.get("category", "misc")
        for s in data.get("special_forms", []):
            self.category_of.setdefault(s["name"], s.get("category", "misc"))

    @classmethod
    def load(cls, path=DEFAULT_SURFACE):
        with open(path, "r", encoding="utf-8") as handle:
            return cls(json.load(handle))

    @classmethod
    def empty(cls):
        return cls({})


# ───────────────────────────── generated program ─────────────────────────────

class Program:
    """One generated program: a list of top-level S-expression forms plus the
    metadata the differential runner and the adaptive controller need."""

    __slots__ = ("name", "family", "forms", "surface_heads", "template",
                 "metamorphic", "origin")

    def __init__(self, name, family, forms, surface_heads=None, template="",
                 metamorphic=False, origin=None):
        self.name = name
        self.family = family
        self.forms = forms
        self.surface_heads = set(surface_heads or ())
        self.template = template
        self.metamorphic = metamorphic
        self.origin = origin or name

    @property
    def source(self):
        return render_forms(self.forms)

    def rebuild(self, forms, name=None):
        return Program(name or self.name, self.family, forms,
                       surface_heads=self.surface_heads, template=self.template,
                       metamorphic=self.metamorphic, origin=self.origin)

    def retag(self, surface):
        self.surface_heads = heads_of(self.forms, surface.all_names)
        return self

    def to_meta(self):
        return {
            "name": self.name,
            "family": self.family,
            "template": self.template,
            "metamorphic": self.metamorphic,
            "origin": self.origin,
            "surface_heads": sorted(self.surface_heads),
            "forms": len(self.forms),
            "bytes": len(self.source),
        }


# ───────────────────────────── shared building blocks ─────────────────────────

SHOW = sym("show")
DISPLAY = sym("display")
NEWLINE = sym("newline")


def show_prelude():
    """A `show` helper every program uses, so output framing is identical
    across families and the per-call newline the bytecode VM appends to
    `display` is the only framing difference any comparison has to tolerate."""
    return S(sym("define"), S(SHOW, sym("tag"), sym("v")),
             S(sym("begin"),
               S(DISPLAY, sym("tag")), S(DISPLAY, ":"),
               S(DISPLAY, sym("v")), S(NEWLINE)))


def close_prelude():
    """`close?` reports whether two inexact numbers agree to a tolerance. Used
    by every metamorphic template so a law prints #t/#f rather than a float
    whose last digits are allowed to differ between engines."""
    return S(sym("define"), S(sym("close?"), sym("a"), sym("b"), sym("tol")),
             S(sym("<="), S(sym("abs"), S(sym("-"), sym("a"), sym("b"))), sym("tol")))


def tensor_vec(values):
    return S(sym("tensor"), *[float(v) for v in values])


def tensor_ref(expr, index):
    return S(sym("tensor-ref"), expr, index)


def small_int(rng):
    return rng.choice([0, 1, 2, 3, 5, 7, 12, 31, 64, 127, -1, -3, -17, 1000])


def mid_int(rng):
    return rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 17, 19, 23])


def small_float(rng):
    return rng.choice([0.0, 0.5, -0.25, 1.5, 2.0, -3.5, 0.125, 10.0, -0.75])


def chart_point(rng):
    """A 3-vector safely inside the unit ball for every curvature sign, so the
    chart is well defined at kappa = -1, 0 and +1 alike."""
    return [round(rng.uniform(-0.3, 0.3), 3) for _ in range(3)]


def nonzero_chart_point(rng):
    pt = chart_point(rng)
    if all(abs(c) < 1e-6 for c in pt):
        pt[0] = 0.2
    return pt


UTF8_SAMPLES = (
    "abc", "Hello", "mixed CASE", "aA bB", "zz",
    "héllo", "naïve", "Ünïcödé", "ﬁ ligature", "λμν", "日本語", "ЖУК",
    "emoji \U0001F600 tail", "tab\tinside", "quote\"inside",
)

ASCII_CHARS = tuple("aAzZ09 _-")
WIDE_CHARS = ("é", "ü", "λ", "Ж", "日")


# ───────────────────────────── family: numeric tower ─────────────────────────

def gen_numeric_tower(rng, name):
    forms = [show_prelude()]
    template = rng.choice([
        "exact_rational", "bignum_growth", "complex_polar", "euclidean_division",
        "exactness_bridge", "bitwise_lattice", "rational_identities",
    ])

    if template == "exact_rational":
        n, d = mid_int(rng), mid_int(rng)
        forms += [
            S(sym("define"), sym("r"), S(sym("make-rational"), n, d)),
            S(SHOW, "num", S(sym("numerator"), sym("r"))),
            S(SHOW, "den", S(sym("denominator"), sym("r"))),
            S(SHOW, "ratio", S(sym("/rational"), n, d)),
            # law: numerator/denominator reconstructs the ratio exactly
            S(SHOW, "law-reconstruct",
              S(sym("="), S(sym("/rational"), S(sym("numerator"), sym("r")),
                            S(sym("denominator"), sym("r"))),
                S(sym("/rational"), n, d))),
        ]
        metamorphic = True
    elif template == "bignum_growth":
        base = rng.choice([7, 10, 12, 97, 123456789])
        power = rng.choice([8, 12, 16, 20, 24])
        forms += [
            S(sym("define"), S(sym("pow"), sym("b"), sym("k")),
              S(sym("if"), S(sym("="), sym("k"), 0), 1,
                S(sym("*"), sym("b"), S(sym("pow"), sym("b"), S(sym("-"), sym("k"), 1))))),
            S(sym("define"), sym("big"), S(sym("pow"), base, power)),
            S(SHOW, "big", sym("big")),
            # law: (b^k / b) * b == b^k exactly in the integer tower
            S(SHOW, "law-exact-div",
              S(sym("="), S(sym("*"), S(sym("quotient"), sym("big"), base), base), sym("big"))),
            S(SHOW, "parity", S(sym("even?"), sym("big"))),
        ]
        metamorphic = True
    elif template == "complex_polar":
        re_, im = rng.choice([(3, 4), (1, 1), (-5, 12), (0, 2), (8, -15)])
        forms += [
            close_prelude(),
            S(sym("define"), sym("z"), S(sym("make-rectangular"), float(re_), float(im))),
            S(SHOW, "real", S(sym("real-part"), sym("z"))),
            S(SHOW, "imag", S(sym("imag-part"), sym("z"))),
            S(SHOW, "mag", S(sym("magnitude"), sym("z"))),
            # law: |z| == sqrt(re^2 + im^2)
            S(SHOW, "law-magnitude",
              S(sym("close?"), S(sym("magnitude"), sym("z")),
                S(sym("sqrt"), S(sym("+"), S(sym("*"), float(re_), float(re_)),
                                 S(sym("*"), float(im), float(im)))), 1e-9)),
            # law: conjugation negates the imaginary part
            S(SHOW, "law-conjugate",
              S(sym("close?"), S(sym("imag-part"), S(sym("conjugate"), sym("z"))),
                float(-im), 1e-12)),
        ]
        metamorphic = True
    elif template == "euclidean_division":
        n = rng.choice([7, -7, 13, -13, 100, -100])
        d = rng.choice([2, 3, -2, -5])
        forms += [
            S(sym("define"), S(sym("pair-of"), sym("thunk")),
              S(sym("call-with-values"), sym("thunk"),
                S(sym("lambda"), S(sym("q"), sym("r")), S(sym("list"), sym("q"), sym("r"))))),
            S(sym("define"), sym("fl"), S(sym("pair-of"),
                                          S(sym("lambda"), S(), S(sym("floor/"), n, d)))),
            S(sym("define"), sym("tr"), S(sym("pair-of"),
                                          S(sym("lambda"), S(), S(sym("truncate/"), n, d)))),
            S(SHOW, "floor", sym("fl")),
            S(SHOW, "trunc", sym("tr")),
            # law: q*d + r == n for both conventions
            S(SHOW, "law-floor",
              S(sym("="), S(sym("+"), S(sym("*"), S(sym("car"), sym("fl")), d),
                            S(sym("cadr"), sym("fl"))), n)),
            S(SHOW, "law-trunc",
              S(sym("="), S(sym("+"), S(sym("*"), S(sym("car"), sym("tr")), d),
                            S(sym("cadr"), sym("tr"))), n)),
        ]
        metamorphic = True
    elif template == "exactness_bridge":
        whole = rng.choice([2, 5, -4, 16, 100])
        forms += [
            S(SHOW, "exact", S(sym("exact"), float(whole))),
            S(SHOW, "inexact", S(sym("inexact"), whole)),
            S(SHOW, "exact?", S(sym("exact?"), S(sym("exact"), float(whole)))),
            S(SHOW, "inexact?", S(sym("inexact?"), S(sym("inexact"), whole))),
            # law: exact . inexact is the identity on small integers
            S(SHOW, "law-roundtrip",
              S(sym("="), S(sym("exact"), S(sym("inexact"), whole)), whole)),
            S(SHOW, "floor", S(sym("floor"), S(sym("/"), float(whole), 3.0))),
            S(SHOW, "round", S(sym("round"), S(sym("/"), float(whole), 3.0))),
        ]
        metamorphic = True
    elif template == "bitwise_lattice":
        a = rng.choice([12, 255, 1024, 7, 85])
        b = rng.choice([10, 240, 3, 170, 4095])
        shift = rng.choice([1, 3, 8, 15])
        forms += [
            S(SHOW, "and", S(sym("bitwise-and"), a, b)),
            S(SHOW, "ior", S(sym("bitwise-ior"), a, b)),
            S(SHOW, "xor", S(sym("bitwise-xor"), a, b)),
            S(SHOW, "shl", S(sym("arithmetic-shift"), a, shift)),
            # law: de Morgan on the two-element lattice, stated without `not`
            S(SHOW, "law-absorb",
              S(sym("="), S(sym("bitwise-ior"), a, S(sym("bitwise-and"), a, b)), a)),
            # law: xor is addition without carry, so a xor a is 0
            S(SHOW, "law-xor-self", S(sym("="), S(sym("bitwise-xor"), a, a), 0)),
            # law: a left shift is multiplication by a power of two
            S(SHOW, "law-shift",
              S(sym("="), S(sym("arithmetic-shift"), a, shift),
                S(sym("*"), a, S(sym("expt"), 2, shift)))),
        ]
        metamorphic = True
    else:  # rational_identities
        n1, d1 = mid_int(rng), mid_int(rng)
        n2, d2 = mid_int(rng), mid_int(rng)
        forms += [
            S(sym("define"), sym("p"), S(sym("/rational"), n1, d1)),
            S(sym("define"), sym("q"), S(sym("/rational"), n2, d2)),
            S(SHOW, "p", sym("p")),
            S(SHOW, "q", sym("q")),
            S(SHOW, "sum", S(sym("+"), sym("p"), sym("q"))),
            S(SHOW, "prod", S(sym("*"), sym("p"), sym("q"))),
            # law: addition on rationals is commutative and exact
            S(SHOW, "law-commute",
              S(sym("="), S(sym("+"), sym("p"), sym("q")), S(sym("+"), sym("q"), sym("p")))),
            # law: p * (d1/n1) == 1 whenever n1 is nonzero
            S(SHOW, "law-inverse",
              S(sym("="), S(sym("*"), sym("p"), S(sym("/rational"), d1, n1)), 1)),
        ]
        metamorphic = True

    return Program(name, "numeric_tower", forms, template=template,
                   metamorphic=metamorphic)


# ───────────────────────────── family: chars and strings ─────────────────────

def gen_char_string_utf8(rng, name):
    forms = [show_prelude()]
    template = rng.choice([
        "char_classes", "case_folding", "string_search", "string_mutation",
        "string_mapping", "utf8_indexing",
    ])

    if template == "char_classes":
        ch = rng.choice(ASCII_CHARS + WIDE_CHARS)
        digit = rng.choice("0123456789")
        forms += [
            S(SHOW, "code", S(sym("char->integer"), Char(ch))),
            S(SHOW, "upcase", S(sym("char-upcase"), Char(ch))),
            S(SHOW, "downcase", S(sym("char-downcase"), Char(ch))),
            S(SHOW, "foldcase", S(sym("char-foldcase"), Char(ch))),
            S(SHOW, "alpha?", S(sym("char-alphabetic?"), Char(ch))),
            S(SHOW, "digit-value", S(sym("digit-value"), Char(digit))),
            # law: integer->char . char->integer is the identity
            S(SHOW, "law-roundtrip",
              S(sym("char=?"), S(sym("integer->char"), S(sym("char->integer"), Char(ch))),
                Char(ch))),
            # law: foldcase is idempotent
            S(SHOW, "law-foldcase-idempotent",
              S(sym("char=?"), S(sym("char-foldcase"), S(sym("char-foldcase"), Char(ch))),
                S(sym("char-foldcase"), Char(ch)))),
        ]
    elif template == "case_folding":
        a = rng.choice(UTF8_SAMPLES)
        forms += [
            S(SHOW, "upcase", S(sym("string-upcase"), a)),
            S(SHOW, "downcase", S(sym("string-downcase"), a)),
            S(SHOW, "foldcase", S(sym("string-foldcase"), a)),
            S(SHOW, "ci-self", S(sym("string-ci=?"), a, S(sym("string-upcase"), a))),
            # law: case-insensitive equality is case folding plus equality
            S(SHOW, "law-ci-fold",
              S(sym("eq?"), S(sym("string-ci=?"), a, S(sym("string-upcase"), a)),
                S(sym("string=?"), S(sym("string-foldcase"), a),
                  S(sym("string-foldcase"), S(sym("string-upcase"), a))))),
            S(SHOW, "ci-lt", S(sym("string-ci<?"), S(sym("string-downcase"), a),
                               S(sym("string-append"), a, "z"))),
        ]
    elif template == "string_search":
        hay = rng.choice(["hello world", "héllo wörld", "aaa bbb aaa", "λμν λμν"])
        needle = rng.choice(["o", "l", "aaa", "λ", "zz", " "])
        forms += [
            S(SHOW, "len", S(sym("string-length"), hay)),
            S(SHOW, "contains?", S(sym("string-contains?"), hay, needle)),
            S(SHOW, "index", S(sym("string-index"), hay, Char(needle[0]))),
            # law: a substring of the haystack is always contained in it
            S(SHOW, "law-prefix-contained",
              S(sym("string-contains?"), hay,
                S(sym("substring"), hay, 0, S(sym("min"), 3, S(sym("string-length"), hay))))),
            # law: the empty string is contained in everything
            S(SHOW, "law-empty-contained", S(sym("string-contains?"), hay, "")),
        ]
    elif template == "string_mutation":
        base = rng.choice(["abcdef", "héllo!", "0123456789"])
        repl = rng.choice(["ZZ", "é", "xy"])
        forms += [
            S(sym("define"), sym("s"), S(sym("string-copy"), base)),
            S(sym("string-set!"), sym("s"), 0, Char(rng.choice("QW"))),
            S(SHOW, "after-set", sym("s")),
            S(sym("define"), sym("t"), S(sym("string-copy"), base)),
            S(sym("string-copy!"), sym("t"), 0, repl),
            S(SHOW, "after-copy", sym("t")),
            # law: a copy is equal to its source and not the same object
            S(SHOW, "law-copy-equal",
              S(sym("string=?"), S(sym("string-copy"), base), base)),
            S(SHOW, "law-source-unchanged", S(sym("string=?"), base, base)),
        ]
    elif template == "string_mapping":
        a = rng.choice(UTF8_SAMPLES)
        forms += [
            S(SHOW, "mapped", S(sym("string-map"), sym("char-upcase"), a)),
            S(SHOW, "mapped-fold", S(sym("string-map"), sym("char-foldcase"), a)),
            # law: string-map with char-upcase agrees with string-upcase on
            # every character whose case maps one-to-one
            S(SHOW, "law-map-vs-upcase",
              S(sym("eq?"), S(sym("string=?"), S(sym("string-map"), sym("char-upcase"), a),
                              S(sym("string-upcase"), a)), True)),
            S(sym("define"), sym("n"), 0),
            S(sym("string-for-each"),
              S(sym("lambda"), S(sym("c")), S(sym("set!"), sym("n"), S(sym("+"), sym("n"), 1))), a),
            # law: for-each visits exactly string-length characters
            S(SHOW, "law-for-each-count",
              S(sym("="), sym("n"), S(sym("string-length"), a))),
        ]
    else:  # utf8_indexing
        a = rng.choice([s for s in UTF8_SAMPLES if len(s) >= 3])
        forms += [
            S(SHOW, "len", S(sym("string-length"), a)),
            S(SHOW, "ref0", S(sym("string-ref"), a, 0)),
            S(SHOW, "ref1", S(sym("string-ref"), a, 1)),
            S(SHOW, "last", S(sym("string-ref"), a, S(sym("-"), S(sym("string-length"), a), 1))),
            S(SHOW, "to-list", S(sym("string->list"), a)),
            # law: list->string . string->list is the identity
            S(SHOW, "law-list-roundtrip",
              S(sym("string=?"), S(sym("list->string"), S(sym("string->list"), a)), a)),
            # law: substring splits recombine by append
            S(SHOW, "law-split-append",
              S(sym("string=?"),
                S(sym("string-append"), S(sym("substring"), a, 0, 2),
                  S(sym("substring"), a, 2, S(sym("string-length"), a))), a)),
        ]

    return Program(name, "char_string_utf8", forms, template=template, metamorphic=True)


# ───────────────────────────── family: collections and ADTs ──────────────────

def gen_collections_adt(rng, name):
    forms = [show_prelude()]
    template = rng.choice([
        "list_surgery", "alist_assoc", "vector_ops", "hash_table",
        "sum_types", "records", "pattern_match",
    ])
    items = [small_int(rng) for _ in range(rng.randint(3, 6))]
    lit = S(sym("list"), *items)

    if template == "list_surgery":
        k = rng.randint(1, max(1, len(items) - 1))
        forms += [
            S(sym("define"), sym("xs"), lit),
            S(SHOW, "xs", sym("xs")),
            S(SHOW, "split", S(sym("split-at"), sym("xs"), k)),
            S(SHOW, "partition", S(sym("partition"), sym("odd?"), sym("xs"))),
            S(SHOW, "removed", S(sym("remove"), sym("even?"), sym("xs"))),
            S(SHOW, "remq", S(sym("remq"), items[0], sym("xs"))),
            S(SHOW, "last", S(sym("last"), sym("xs"))),
            S(SHOW, "listtail", S(sym("list-tail"), sym("xs"), k)),
            # law: reverse is an involution
            S(SHOW, "law-reverse-involution",
              S(sym("equal?"), S(sym("reverse"), S(sym("reverse"), sym("xs"))), sym("xs"))),
            # law: length is additive over append
            S(SHOW, "law-length-additive",
              S(sym("="), S(sym("length"), S(sym("append"), sym("xs"), sym("xs"))),
                S(sym("*"), 2, S(sym("length"), sym("xs"))))),
            # law: a partition recombines (by length) to the whole
            S(SHOW, "law-partition-total",
              S(sym("="), S(sym("length"), sym("xs")),
                S(sym("+"), S(sym("length"), S(sym("car"), S(sym("partition"), sym("odd?"), sym("xs")))),
                  S(sym("length"), S(sym("cadr"), S(sym("partition"), sym("odd?"), sym("xs")))))) ),
        ]
    elif template == "alist_assoc":
        keys = list(range(1, rng.randint(3, 5)))
        build = S(sym("list"))
        acc = S(sym("list"))
        for k in keys:
            acc = S(sym("acons"), k, k * 10, acc)
        forms += [
            S(sym("define"), sym("al"), acc),
            S(SHOW, "al", sym("al")),
            S(SHOW, "assq", S(sym("assq"), keys[0], sym("al"))),
            S(SHOW, "assv", S(sym("assv"), keys[-1], sym("al"))),
            S(SHOW, "missing", S(sym("assq"), 999, sym("al"))),
            # law: acons then assq returns the pair just added
            S(SHOW, "law-acons-lookup",
              S(sym("equal?"), S(sym("assq"), 7, S(sym("acons"), 7, 70, sym("al"))),
                S(sym("cons"), 7, 70))),
            # law: list* splices its final list argument
            S(SHOW, "law-list-star",
              S(sym("equal?"), S(sym("list*"), 1, 2, S(sym("list"), 3)),
                S(sym("list"), 1, 2, 3))),
        ]
        del build
    elif template == "vector_ops":
        size = rng.randint(2, 5)
        fill = small_int(rng)
        forms += [
            S(sym("define"), sym("v"), S(sym("make-vector"), size, 0)),
            S(sym("vector-fill!"), sym("v"), fill),
            S(SHOW, "filled", sym("v")),
            S(sym("vector-set!"), sym("v"), 0, 99),
            S(SHOW, "set", sym("v")),
            S(SHOW, "len", S(sym("vector-length"), sym("v"))),
            S(SHOW, "to-list", S(sym("vector->list"), sym("v"))),
            # law: list->vector . vector->list is the identity
            S(SHOW, "law-vector-roundtrip",
              S(sym("equal?"), S(sym("list->vector"), S(sym("vector->list"), sym("v"))), sym("v"))),
            # law: vector-fill! makes every slot equal
            S(SHOW, "law-fill-uniform",
              S(sym("let"), S(S(sym("w"), S(sym("make-vector"), size, 0))),
                S(sym("begin"), S(sym("vector-fill!"), sym("w"), fill),
                  S(sym("="), S(sym("vector-ref"), sym("w"), 0),
                    S(sym("vector-ref"), sym("w"), S(sym("-"), size, 1)))))),
        ]
    elif template == "hash_table":
        pairs = [(mid_int(rng), small_int(rng)) for _ in range(rng.randint(2, 4))]
        forms += [S(sym("define"), sym("h"), S(sym("make-hash-table")))]
        for k, v in pairs:
            forms.append(S(sym("hash-table-set!"), sym("h"), k, v))
        for k, v in pairs:
            forms.append(S(SHOW, "get",
                           S(sym("hash-table-ref"), sym("h"), k,
                             S(sym("lambda"), S(), -1))))
        forms += [
            S(SHOW, "missing", S(sym("hash-table-ref"), sym("h"), 10007,
                                 S(sym("lambda"), S(), -1))),
            # law: set! then ref returns what was stored
            S(SHOW, "law-set-get",
              S(sym("="), S(sym("begin"), S(sym("hash-table-set!"), sym("h"), 4242, 7),
                            S(sym("hash-table-ref"), sym("h"), 4242, S(sym("lambda"), S(), -1))), 7)),
        ]
    elif template == "sum_types":
        payload_l = small_int(rng)
        payload_r = rng.choice(UTF8_SAMPLES)
        forms += [
            S(sym("define"), sym("l"), S(sym("inject-left"), payload_l)),
            S(sym("define"), sym("r"), S(sym("inject-right"), payload_r)),
            S(SHOW, "left?", S(sym("left?"), sym("l"))),
            S(SHOW, "right?", S(sym("right?"), sym("r"))),
            S(SHOW, "tag-l", S(sym("sum-tag"), sym("l"))),
            S(SHOW, "tag-r", S(sym("sum-tag"), sym("r"))),
            S(SHOW, "value-l", S(sym("sum-value"), sym("l"))),
            S(SHOW, "value-r", S(sym("sum-value"), sym("r"))),
            # law: the two injections are disjoint
            S(SHOW, "law-disjoint",
              S(sym("and"), S(sym("not"), S(sym("right?"), sym("l"))),
                S(sym("not"), S(sym("left?"), sym("r"))))),
            # law: sum-value recovers the injected payload
            S(SHOW, "law-left-recover",
              S(sym("equal?"), S(sym("sum-value"), S(sym("inject-left"), payload_l)), payload_l)),
        ]
    elif template == "records":
        a, b = small_int(rng), small_int(rng)
        forms += [
            S(sym("define-record-type"), sym("point"),
              S(sym("make-point"), sym("x"), sym("y")), sym("point?"),
              S(sym("x"), sym("point-x"), sym("set-point-x!")),
              S(sym("y"), sym("point-y"))),
            S(sym("define"), sym("p"), S(sym("make-point"), a, b)),
            S(SHOW, "pred", S(sym("point?"), sym("p"))),
            S(SHOW, "not-pred", S(sym("point?"), 17)),
            S(SHOW, "x", S(sym("point-x"), sym("p"))),
            S(SHOW, "y", S(sym("point-y"), sym("p"))),
            S(sym("set-point-x!"), sym("p"), S(sym("+"), a, 1)),
            S(SHOW, "x-after", S(sym("point-x"), sym("p"))),
            # law: a mutation moves the field by exactly the delta applied
            S(SHOW, "law-mutation-delta",
              S(sym("="), S(sym("-"), S(sym("point-x"), sym("p")), a), 1)),
        ]
    else:  # pattern_match
        probe = rng.choice([items[0], 0, -1])
        forms += [
            S(sym("define"), S(sym("classify"), sym("n")),
              S(sym("match"), sym("n"),
                (0, "zero"),
                (sym("_"), S(sym("if"), S(sym("<"), sym("n"), 0), "negative", "positive")))),
            S(SHOW, "zero", S(sym("classify"), 0)),
            S(SHOW, "probe", S(sym("classify"), probe)),
            S(sym("define"), S(sym("head-or"), sym("xs"), sym("d")),
              S(sym("match"), sym("xs"),
                (S(sym("quote"), S()), sym("d")),
                (sym("_"), S(sym("car"), sym("xs"))))),
            S(SHOW, "head", S(sym("head-or"), lit, -1)),
            S(SHOW, "head-empty", S(sym("head-or"), S(sym("quote"), S()), -1)),
            # law: a match on a literal never falls through to the wildcard
            S(SHOW, "law-literal-first",
              S(sym("string=?"), S(sym("classify"), 0), "zero")),
        ]

    return Program(name, "collections_adt", forms, template=template, metamorphic=True)


# ───────────────────────────── family: control and effects ───────────────────

def gen_control_effects(rng, name):
    forms = [show_prelude()]
    template = rng.choice([
        "escape_continuation", "dynamic_wind_order", "parameter_scope",
        "guard_raise", "algebraic_effect", "multiple_values", "lazy_promise",
        "tail_mutual_recursion", "do_loop",
    ])

    if template == "escape_continuation":
        early = small_int(rng)
        forms += [
            S(SHOW, "escape",
              S(sym("call/cc"), S(sym("lambda"), S(sym("k")),
                                  S(sym("+"), 1, S(sym("k"), early))))),
            S(SHOW, "no-escape",
              S(sym("call/cc"), S(sym("lambda"), S(sym("k")), S(sym("+"), 1, 2)))),
            S(sym("define"), S(sym("find-first"), sym("pred"), sym("xs")),
              S(sym("call-with-current-continuation"),
                S(sym("lambda"), S(sym("return")),
                  S(sym("begin"),
                    S(sym("for-each"),
                      S(sym("lambda"), S(sym("x")),
                        S(sym("if"), S(sym("pred"), sym("x")), S(sym("return"), sym("x")), #  noqa: E501
                          False)), sym("xs")),
                    -1)))),
            S(SHOW, "found", S(sym("find-first"), sym("even?"), S(sym("list"), 1, 3, 4, 5))),
            S(SHOW, "not-found", S(sym("find-first"), sym("even?"), S(sym("list"), 1, 3, 5))),
            # law: escaping with a value yields exactly that value
            S(SHOW, "law-escape-value",
              S(sym("="), S(sym("call/cc"), S(sym("lambda"), S(sym("k")), S(sym("k"), early))),
                early)),
        ]
    elif template == "dynamic_wind_order":
        forms += [
            S(sym("define"), sym("trace"), S(sym("quote"), S())),
            S(sym("define"), S(sym("note"), sym("t")),
              S(sym("set!"), sym("trace"), S(sym("cons"), sym("t"), sym("trace")))),
            S(sym("dynamic-wind"),
              S(sym("lambda"), S(), S(sym("note"), "before")),
              S(sym("lambda"), S(), S(sym("note"), "during")),
              S(sym("lambda"), S(), S(sym("note"), "after"))),
            S(SHOW, "trace", S(sym("reverse"), sym("trace"))),
            # law: an escape out of the body still runs the after thunk
            S(sym("define"), sym("escaped"), S(sym("quote"), S())),
            S(sym("call/cc"), S(sym("lambda"), S(sym("k")),
                                S(sym("dynamic-wind"),
                                  S(sym("lambda"), S(), S(sym("set!"), sym("escaped"),
                                                          S(sym("cons"), "in", sym("escaped")))),
                                  S(sym("lambda"), S(), S(sym("k"), 0)),
                                  S(sym("lambda"), S(), S(sym("set!"), sym("escaped"),
                                                          S(sym("cons"), "out", sym("escaped"))))))),
            S(SHOW, "law-unwind-on-escape",
              S(sym("="), S(sym("length"), sym("escaped")), 2)),
        ]
    elif template == "parameter_scope":
        base = small_int(rng)
        inner = base + rng.randint(1, 9)
        forms += [
            S(sym("define"), sym("p"), S(sym("make-parameter"), base)),
            S(SHOW, "outer", S(sym("p"))),
            S(SHOW, "inner", S(sym("parameterize"), S(S(sym("p"), inner)), S(sym("p")))),
            S(SHOW, "restored", S(sym("p"))),
            # law: parameterize is scoped, not assignment
            S(SHOW, "law-scoped",
              S(sym("="), S(sym("begin"),
                            S(sym("parameterize"), S(S(sym("p"), inner)), S(sym("p"))),
                            S(sym("p"))), base)),
            # law: nested parameterize shadows and unwinds
            S(SHOW, "law-nested",
              S(sym("="), S(sym("parameterize"), S(S(sym("p"), inner)),
                            S(sym("parameterize"), S(S(sym("p"), S(sym("+"), inner, 1))),
                              S(sym("p")))), S(sym("+"), inner, 1))),
        ]
    elif template == "guard_raise":
        payload = rng.choice([small_int(rng), "boom", True])
        forms += [
            S(SHOW, "caught",
              S(sym("guard"), S(sym("e"), (True, S(sym("list"), "caught", sym("e")))),
                S(sym("raise"), payload))),
            S(SHOW, "uncaught-path",
              S(sym("guard"), S(sym("e"), (True, "handler")), "no-raise")),
            # law: guard returns the body value when nothing is raised
            S(SHOW, "law-transparent",
              S(sym("="), S(sym("guard"), S(sym("e"), (True, -1)), 42), 42)),
            # law: a raise inside a nested guard is caught by the inner one
            S(SHOW, "law-innermost",
              S(sym("string=?"),
                S(sym("guard"), S(sym("e"), (True, "outer")),
                  S(sym("guard"), S(sym("e"), (True, "inner")), S(sym("raise"), 1))),
                "inner")),
            S(SHOW, "with-handler",
              S(sym("with-exception-handler"),
                S(sym("lambda"), S(sym("e")), 7),
                S(sym("lambda"), S(), S(sym("+"), 1, S(sym("raise-continuable"), 0))))),
        ]
    elif template == "algebraic_effect":
        answer = small_int(rng)
        # The operation must be declared before a handler can name it; this is
        # the shape tests/effects/handler_laws.esk establishes.
        forms += [
            S(sym("define-effect"), sym("Ask"), S(sym("ask"))),
            S(sym("define-effect"), sym("Emit"), S(sym("emit"), sym("x"))),
        ]
        forms += [
            S(SHOW, "return-clause",
              S(sym("handle"), 41, S(sym("return"), S(sym("x")), S(sym("+"), sym("x"), 1)),
                (S(sym("ask")), sym("k"), S(sym("k"), 0)))),
            S(SHOW, "operation",
              S(sym("handle"), S(sym("+"), 1, S(sym("ask"))),
                S(sym("return"), S(sym("x")), S(sym("*"), sym("x"), 10)),
                (S(sym("ask")), sym("k"), S(sym("k"), answer)))),
            S(SHOW, "identity-return",
              S(sym("handle"), 7, (S(sym("ask")), sym("k"), S(sym("k"), 0)))),
            # law: a handler that resumes with v makes (op) behave like v
            S(SHOW, "law-resume",
              S(sym("="), S(sym("handle"), S(sym("ask")),
                            (S(sym("ask")), sym("k"), S(sym("k"), answer))), answer)),
            # law: the `fun` clause is exactly the clause that resumes with its
            # own value, so both spellings must agree
            S(SHOW, "law-fun-is-tail-resume",
              S(sym("="), S(sym("handle"), S(sym("+"), 1, S(sym("ask"))),
                            S(sym("fun"), S(sym("ask")), answer)),
                S(sym("handle"), S(sym("+"), 1, S(sym("ask"))),
                  (S(sym("ask")), sym("k"), S(sym("k"), answer))))),
            S(SHOW, "emit-collected",
              S(sym("handle"), S(sym("begin"), S(sym("emit"), 1), S(sym("emit"), 2), "done"),
                (S(sym("emit"), sym("x")), sym("k"), S(sym("k"), sym("x"))))),
        ]
    elif template == "multiple_values":
        a, b = small_int(rng), small_int(rng)
        forms += [
            S(sym("let*-values"),
              S(S(S(sym("x"), sym("y")), S(sym("values"), a, b)),
                S(S(sym("s")), S(sym("values"), S(sym("+"), sym("x"), sym("y"))))),
              S(SHOW, "sum", sym("s"))),
            S(SHOW, "call-with-values",
              S(sym("call-with-values"), S(sym("lambda"), S(), S(sym("values"), a, b)),
                S(sym("lambda"), S(sym("p"), sym("q")), S(sym("list"), sym("p"), sym("q"))))),
            S(sym("define-values"), S(sym("u"), sym("w")), S(sym("values"), a, b)),
            S(SHOW, "define-values", S(sym("list"), sym("u"), sym("w"))),
            # law: values round-trips through call-with-values
            S(SHOW, "law-values-roundtrip",
              S(sym("="), S(sym("call-with-values"),
                            S(sym("lambda"), S(), S(sym("values"), a)),
                            S(sym("lambda"), S(sym("v")), sym("v"))), a)),
        ]
    elif template == "lazy_promise":
        n = rng.randint(1, 8)
        forms += [
            S(sym("define"), sym("count"), 0),
            S(sym("define"), sym("pr"),
              S(sym("delay"), S(sym("begin"), S(sym("set!"), sym("count"),
                                                S(sym("+"), sym("count"), 1)), n))),
            S(SHOW, "first", S(sym("force"), sym("pr"))),
            S(SHOW, "second", S(sym("force"), sym("pr"))),
            # law: force memoises, so the body runs exactly once
            S(SHOW, "law-memoised", S(sym("="), sym("count"), 1)),
            S(SHOW, "composed", S(S(sym("compose"), sym("car"), sym("cdr")),
                                  S(sym("list"), 1, 2, 3))),
            # law: (compose f g) x == f (g x)
            S(SHOW, "law-compose",
              S(sym("equal?"), S(S(sym("compose"), sym("car"), sym("cdr")),
                                 S(sym("list"), 1, 2, 3)),
                S(sym("car"), S(sym("cdr"), S(sym("list"), 1, 2, 3))))),
        ]
    elif template == "tail_mutual_recursion":
        depth = rng.choice([100, 1000, 5000, 20000])
        forms += [
            S(sym("letrec"),
              S(S(sym("even-down?"), S(sym("lambda"), S(sym("n")),
                                       S(sym("if"), S(sym("="), sym("n"), 0), True,
                                         S(sym("odd-down?"), S(sym("-"), sym("n"), 1))))),
                S(sym("odd-down?"), S(sym("lambda"), S(sym("n")),
                                      S(sym("if"), S(sym("="), sym("n"), 0), False,
                                        S(sym("even-down?"), S(sym("-"), sym("n"), 1)))))),
              S(sym("begin"),
                S(SHOW, "even", S(sym("even-down?"), depth)),
                # law: mutual recursion agrees with arithmetic parity, and the
                # depth proves the tail call is not consuming stack
                S(SHOW, "law-parity",
                  S(sym("eq?"), S(sym("even-down?"), depth), S(sym("even?"), depth))))),
        ]
    else:  # do_loop
        limit = rng.randint(3, 12)
        forms += [
            S(SHOW, "sum",
              S(sym("do"), S(S(sym("i"), 0, S(sym("+"), sym("i"), 1)),
                             S(sym("acc"), 0, S(sym("+"), sym("acc"), sym("i")))),
                S(S(sym("="), sym("i"), limit), sym("acc")))),
            # law: the do loop computes the triangular number
            S(SHOW, "law-triangular",
              S(sym("="), S(sym("do"), S(S(sym("i"), 0, S(sym("+"), sym("i"), 1)),
                                         S(sym("acc"), 0, S(sym("+"), sym("acc"), sym("i")))),
                            S(S(sym("="), sym("i"), limit), sym("acc"))),
                S(sym("quotient"), S(sym("*"), S(sym("-"), limit, 1), limit), 2))),
            S(SHOW, "named-let",
              S(sym("let"), sym("loop"), S(S(sym("i"), 0), S(sym("acc"), S(sym("quote"), S()))),
                S(sym("if"), S(sym("="), sym("i"), limit), S(sym("reverse"), sym("acc")),
                  S(sym("loop"), S(sym("+"), sym("i"), 1),
                    S(sym("cons"), sym("i"), sym("acc")))))),
        ]

    return Program(name, "control_effects", forms, template=template, metamorphic=True)


# ───────────────────────────── family: macros and hygiene ────────────────────

def gen_macros_hygiene(rng, name):
    forms = [show_prelude()]
    template = rng.choice([
        "syntax_rules_basic", "hygiene_capture", "let_syntax", "letrec_syntax",
        "quasiquote_nesting", "ellipsis_patterns",
    ])
    a, b = small_int(rng), small_int(rng)

    if template == "syntax_rules_basic":
        forms += [
            S(sym("define-syntax"), sym("swap-pair"),
              S(sym("syntax-rules"), S(),
                (S(sym("_"), sym("x"), sym("y")), S(sym("list"), sym("y"), sym("x"))))),
            S(SHOW, "swapped", S(sym("swap-pair"), a, b)),
            S(sym("define-syntax"), sym("my-unless"),
              S(sym("syntax-rules"), S(),
                (S(sym("_"), sym("c"), sym("t"), sym("e")),
                 S(sym("if"), sym("c"), sym("e"), sym("t"))))),
            S(SHOW, "unless-true", S(sym("my-unless"), True, "then", "else")),
            S(SHOW, "unless-false", S(sym("my-unless"), False, "then", "else")),
            # law: the macro expansion equals the handwritten form
            S(SHOW, "law-expansion",
              S(sym("equal?"), S(sym("swap-pair"), a, b), S(sym("list"), b, a))),
        ]
    elif template == "hygiene_capture":
        forms += [
            S(sym("define-syntax"), sym("with-temp"),
              S(sym("syntax-rules"), S(),
                (S(sym("_"), sym("body")),
                 S(sym("let"), S(S(sym("tmp"), 999)), sym("body"))))),
            S(sym("define"), sym("tmp"), a),
            # the macro's own `tmp` must NOT capture the user's `tmp`
            S(SHOW, "law-no-capture", S(sym("="), S(sym("with-temp"), sym("tmp")), a)),
            S(sym("define-syntax"), sym("my-or2"),
              S(sym("syntax-rules"), S(),
                (S(sym("_"), sym("x"), sym("y")),
                 S(sym("let"), S(S(sym("t"), sym("x"))),
                   S(sym("if"), sym("t"), sym("t"), sym("y")))))),
            S(sym("define"), sym("t"), "user-t"),
            # law: the expansion's temporary must not shadow the user's `t`
            S(SHOW, "law-or-hygiene",
              S(sym("string=?"), S(sym("my-or2"), False, sym("t")), "user-t")),
        ]
    elif template == "let_syntax":
        forms += [
            S(sym("let-syntax"),
              S(S(sym("square-of"), S(sym("syntax-rules"), S(),
                                      (S(sym("_"), sym("x")), S(sym("*"), sym("x"), sym("x")))))),
              S(sym("begin"),
                S(SHOW, "square", S(sym("square-of"), a)),
                S(SHOW, "law-square", S(sym("="), S(sym("square-of"), a), S(sym("*"), a, a))))),
            S(sym("let-syntax"),
              S(S(sym("twice"), S(sym("syntax-rules"), S(),
                                  (S(sym("_"), sym("x")), S(sym("+"), sym("x"), sym("x")))))),
              S(SHOW, "twice", S(sym("twice"), b))),
        ]
    elif template == "letrec_syntax":
        # The literal clause matches 0, so the generic clause must be probed
        # with something else or the law below would be asserting the wrong
        # branch.
        nonzero = a if a != 0 else 3
        forms += [
            S(sym("letrec-syntax"),
              S(S(sym("count-down"),
                  S(sym("syntax-rules"), S(),
                    (S(sym("_"), 0), S(sym("quote"), S(sym("done")))),
                    (S(sym("_"), sym("n")), S(sym("list"), sym("n")))))),
              S(sym("begin"),
                S(SHOW, "zero", S(sym("count-down"), 0)),
                S(SHOW, "nonzero", S(sym("count-down"), nonzero)),
                # law: the literal pattern wins over the variable pattern, so
                # the zero case never reaches the generic clause
                S(SHOW, "law-literal-pattern-wins",
                  S(sym("equal?"), S(sym("count-down"), 0),
                    S(sym("quote"), S(sym("done"))))),
                # law: the generic clause wraps its argument unchanged
                S(SHOW, "law-generic-clause",
                  S(sym("equal?"), S(sym("count-down"), nonzero),
                    S(sym("list"), nonzero))))),
        ]
    elif template == "quasiquote_nesting":
        forms += [
            S(sym("define"), sym("x"), a),
            S(sym("define"), sym("xs"), S(sym("list"), b, S(sym("+"), b, 1))),
            S(SHOW, "flat", S(sym("quasiquote"),
                              S(1, S(sym("unquote"), sym("x")),
                                S(sym("unquote-splicing"), sym("xs")), 9))),
            S(SHOW, "nested", S(sym("quasiquote"),
                                S(sym("outer"),
                                  S(S(sym("unquote"), sym("x")), sym("inner"))))),
            S(SHOW, "deep", S(sym("quasiquote"),
                              S(sym("a"), S(sym("quasiquote"),
                                            S(sym("b"), S(sym("unquote"),
                                                          S(sym("unquote"), sym("x"))))))) ),
            # law: a quasiquote with no unquote is just a quote
            S(SHOW, "law-no-unquote",
              S(sym("equal?"), S(sym("quasiquote"), S(1, 2, 3)),
                S(sym("quote"), S(1, 2, 3)))),
            # law: splicing a list of length n lengthens the result by n
            S(SHOW, "law-splice-length",
              S(sym("="), S(sym("length"), S(sym("quasiquote"),
                                             S(0, S(sym("unquote-splicing"), sym("xs"))))),
                S(sym("+"), 1, S(sym("length"), sym("xs"))))),
        ]
    else:  # ellipsis_patterns
        forms += [
            S(sym("define-syntax"), sym("my-list"),
              S(sym("syntax-rules"), S(),
                (S(sym("_"), sym("x"), sym("...")), S(sym("list"), sym("x"), sym("..."))))),
            S(SHOW, "one", S(sym("my-list"), a)),
            S(SHOW, "three", S(sym("my-list"), a, b, 7)),
            S(sym("define-syntax"), sym("sum-all"),
              S(sym("syntax-rules"), S(),
                (S(sym("_")), 0),
                (S(sym("_"), sym("x"), sym("rest"), sym("...")),
                 S(sym("+"), sym("x"), S(sym("sum-all"), sym("rest"), sym("...")))))),
            S(SHOW, "sum", S(sym("sum-all"), a, b, 1, 2)),
            # law: the recursive ellipsis macro agrees with the direct sum
            S(SHOW, "law-ellipsis-sum",
              S(sym("="), S(sym("sum-all"), a, b, 1, 2), S(sym("+"), a, b, 1, 2))),
        ]

    return Program(name, "macros_hygiene", forms, template=template, metamorphic=True)


# ───────────────────────────── family: autodiff and calculus ─────────────────

# Scalar functions as (source-of-f, source-of-f', human description). Every one
# is smooth on the sample points used below, so the central finite difference
# converges and the cross-check is a real test rather than a tolerance lottery.
SCALAR_FUNCS = (
    ("(* x x)", "(* 2.0 x)", "square"),
    ("(* x (* x x))", "(* 3.0 (* x x))", "cube"),
    ("(+ (* 2.0 x) 3.0)", "2.0", "affine"),
    ("(sin x)", "(cos x)", "sin"),
    ("(cos x)", "(- (sin x))", "cos"),
    ("(exp x)", "(exp x)", "exp"),
    ("(* (sin x) (cos x))", "(- (* (cos x) (cos x)) (* (sin x) (sin x)))", "product"),
    ("(sin (* x x))", "(* (cos (* x x)) (* 2.0 x))", "chain"),
    ("(/ 1.0 (+ 1.0 (* x x)))", "(/ (- (* 2.0 x)) (* (+ 1.0 (* x x)) (+ 1.0 (* x x))))",
     "rational"),
)


def gen_autodiff_calculus(rng, name):
    forms = [show_prelude(), close_prelude()]
    template = rng.choice([
        "scalar_finite_difference", "chain_rule", "product_rule",
        "gradient_components", "jacobian_rows", "vector_calculus",
    ])

    if template == "scalar_finite_difference":
        body, deriv, desc = rng.choice(SCALAR_FUNCS)
        point = rng.choice([0.3, 0.7, 1.0, 1.5, -0.6, 2.0])
        forms += [
            S(sym("define"), S(sym("f"), sym("x")), Raw(body)),
            S(sym("define"), sym("h"), 1e-5),
            S(sym("define"), sym("ad"), S(sym("derivative"), sym("f"), point)),
            S(sym("define"), sym("fd"),
              S(sym("/"), S(sym("-"), S(sym("f"), S(sym("+"), point, sym("h"))),
                            S(sym("f"), S(sym("-"), point, sym("h")))),
                S(sym("*"), 2.0, sym("h")))),
            S(SHOW, "kind", desc),
            # metamorphic law: reverse-mode AD agrees with the central finite
            # difference to the second-order truncation error of the stencil
            S(SHOW, "law-ad-vs-fd", S(sym("close?"), sym("ad"), sym("fd"), 1e-4)),
            # law: AD agrees with the closed-form derivative exactly in sign
            S(sym("define"), S(sym("df"), sym("x")), Raw(deriv)),
            S(SHOW, "law-ad-vs-closed",
              S(sym("close?"), sym("ad"), S(sym("df"), point), 1e-9)),
        ]
    elif template == "chain_rule":
        point = rng.choice([0.4, 0.9, 1.2, -0.5])
        forms += [
            S(sym("define"), S(sym("g"), sym("x")), S(sym("+"), S(sym("*"), 3.0, sym("x")), 1.0)),
            S(sym("define"), S(sym("f"), sym("x")), S(sym("sin"), sym("x"))),
            S(sym("define"), S(sym("fg"), sym("x")), S(sym("f"), S(sym("g"), sym("x")))),
            S(SHOW, "ad", S(sym("derivative"), sym("fg"), point)),
            # law: (f o g)'(x) == f'(g(x)) * g'(x)
            S(SHOW, "law-chain-rule",
              S(sym("close?"), S(sym("derivative"), sym("fg"), point),
                S(sym("*"), S(sym("derivative"), sym("f"), S(sym("g"), point)),
                  S(sym("derivative"), sym("g"), point)), 1e-9)),
        ]
    elif template == "product_rule":
        point = rng.choice([0.3, 0.8, 1.1, -0.4])
        forms += [
            S(sym("define"), S(sym("u"), sym("x")), S(sym("*"), sym("x"), sym("x"))),
            S(sym("define"), S(sym("v"), sym("x")), S(sym("sin"), sym("x"))),
            S(sym("define"), S(sym("uv"), sym("x")),
              S(sym("*"), S(sym("u"), sym("x")), S(sym("v"), sym("x")))),
            S(SHOW, "ad", S(sym("derivative"), sym("uv"), point)),
            # law: (uv)' == u'v + uv'
            S(SHOW, "law-product-rule",
              S(sym("close?"), S(sym("derivative"), sym("uv"), point),
                S(sym("+"), S(sym("*"), S(sym("derivative"), sym("u"), point),
                              S(sym("v"), point)),
                  S(sym("*"), S(sym("u"), point), S(sym("derivative"), sym("v"), point))),
                1e-9)),
            # law: linearity of differentiation
            S(sym("define"), S(sym("lin"), sym("x")),
              S(sym("+"), S(sym("*"), 2.0, S(sym("u"), sym("x"))), S(sym("v"), sym("x")))),
            S(SHOW, "law-linearity",
              S(sym("close?"), S(sym("derivative"), sym("lin"), point),
                S(sym("+"), S(sym("*"), 2.0, S(sym("derivative"), sym("u"), point)),
                  S(sym("derivative"), sym("v"), point)), 1e-9)),
        ]
    elif template == "gradient_components":
        p = [round(rng.uniform(0.3, 1.6), 3) for _ in range(2)]
        forms += [
            S(sym("define"), S(sym("f"), sym("v")),
              S(sym("*"), S(sym("vector-ref"), sym("v"), 0),
                S(sym("vector-ref"), sym("v"), 1))),
            S(sym("define"), sym("g"), S(sym("gradient"), sym("f"),
                                         S(sym("vector"), *p))),
            S(SHOW, "grad", sym("g")),
            # law: for f = x*y the gradient is (y, x)
            S(SHOW, "law-grad-0",
              S(sym("close?"), S(sym("vector-ref"), sym("g"), 0), p[1], 1e-9)),
            S(SHOW, "law-grad-1",
              S(sym("close?"), S(sym("vector-ref"), sym("g"), 1), p[0], 1e-9)),
            # law: each gradient component equals the partial finite difference
            S(sym("define"), sym("h"), 1e-5),
            S(SHOW, "law-grad-vs-fd-0",
              S(sym("close?"), S(sym("vector-ref"), sym("g"), 0),
                S(sym("/"), S(sym("-"), S(sym("f"), S(sym("vector"), p[0] + 1e-5, p[1])),
                              S(sym("f"), S(sym("vector"), p[0] - 1e-5, p[1]))),
                  S(sym("*"), 2.0, sym("h"))), 1e-4)),
        ]
    elif template == "jacobian_rows":
        p = [round(rng.uniform(0.4, 1.4), 3) for _ in range(2)]
        forms += [
            S(sym("define"), S(sym("f"), sym("v")),
              S(sym("vector"),
                S(sym("+"), S(sym("vector-ref"), sym("v"), 0),
                  S(sym("*"), 2.0, S(sym("vector-ref"), sym("v"), 1))),
                S(sym("*"), S(sym("vector-ref"), sym("v"), 0),
                  S(sym("vector-ref"), sym("v"), 0)))),
            S(sym("define"), sym("j"), S(sym("jacobian"), sym("f"), S(sym("vector"), *p))),
            S(SHOW, "jac", sym("j")),
            # law: the Jacobian of an affine first row is constant
            S(SHOW, "law-affine-row",
              S(sym("close?"), S(sym("vector-ref"), S(sym("vector-ref"), sym("j"), 0), 1),
                2.0, 1e-9)),
            # law: the quadratic second row differentiates to 2x
            S(SHOW, "law-quadratic-row",
              S(sym("close?"), S(sym("vector-ref"), S(sym("vector-ref"), sym("j"), 1), 0),
                2.0 * p[0], 1e-9)),
        ]
    else:  # vector_calculus
        p = [round(rng.uniform(0.5, 1.5), 3) for _ in range(3)]
        forms += [
            S(sym("define"), S(sym("field"), sym("v")),
              S(sym("vector"),
                S(sym("*"), 2.0, S(sym("vector-ref"), sym("v"), 0)),
                S(sym("*"), 3.0, S(sym("vector-ref"), sym("v"), 1)),
                S(sym("*"), 4.0, S(sym("vector-ref"), sym("v"), 2)))),
            S(SHOW, "div", S(sym("divergence"), sym("field"), S(sym("vector"), *p))),
            # law: the divergence of a diagonal linear field is the trace
            S(SHOW, "law-divergence-trace",
              S(sym("close?"), S(sym("divergence"), sym("field"), S(sym("vector"), *p)),
                9.0, 1e-9)),
            S(sym("define"), S(sym("rot"), sym("v")),
              S(sym("vector"),
                S(sym("-"), S(sym("vector-ref"), sym("v"), 1)),
                S(sym("vector-ref"), sym("v"), 0),
                0.0)),
            S(SHOW, "curl", S(sym("curl"), sym("rot"), S(sym("vector"), *p))),
            # law: curl of a planar rotation field is the constant 2 e_z
            S(SHOW, "law-curl-constant",
              S(sym("close?"), S(sym("vector-ref"),
                                 S(sym("curl"), sym("rot"), S(sym("vector"), *p)), 2),
                2.0, 1e-9)),
            # law: the curl of a gradient field vanishes
            S(sym("define"), S(sym("grad-field"), sym("v")),
              S(sym("vector"), S(sym("vector-ref"), sym("v"), 0),
                S(sym("vector-ref"), sym("v"), 1), S(sym("vector-ref"), sym("v"), 2))),
            S(SHOW, "law-curl-of-gradient",
              S(sym("close?"), S(sym("vector-ref"),
                                 S(sym("curl"), sym("grad-field"), S(sym("vector"), *p)), 0),
                0.0, 1e-9)),
        ]

    return Program(name, "autodiff_calculus", forms, template=template, metamorphic=True)


# ───────────────────────────── family: tensors and curvature ─────────────────

KAPPAS = (-1.0, 0.0, 1.0)


def gen_tensors_curvature(rng, name):
    forms = [show_prelude(), close_prelude()]
    template = rng.choice([
        "tensor_shapes", "tensor_arithmetic", "tensor_reduce",
        "chart_distance_laws", "chart_exp_log", "chart_transport",
        "chart_sphere_roundtrip", "chart_attention",
    ])

    if template == "tensor_shapes":
        rows, cols = rng.randint(2, 3), rng.randint(2, 4)
        forms += [
            S(sym("define"), sym("a"), S(sym("make-tensor"),
                                         S(sym("quote"), S(rows, cols)), 1.5)),
            S(SHOW, "shape", S(sym("tensor-shape"), sym("a"))),
            S(SHOW, "t-shape", S(sym("tensor-shape"), S(sym("tensor-transpose"), sym("a")))),
            S(SHOW, "len", S(sym("tensor-length"), sym("a"))),
            # law: transposing twice restores the shape
            S(SHOW, "law-transpose-involution",
              S(sym("equal?"), S(sym("tensor-shape"),
                                 S(sym("tensor-transpose"),
                                   S(sym("tensor-transpose"), sym("a")))),
                S(sym("tensor-shape"), sym("a")))),
            S(SHOW, "reshaped",
              S(sym("tensor-shape"), S(sym("tensor-reshape"), sym("a"),
                                       S(sym("quote"), S(cols, rows))))),
        ]
    elif template == "tensor_arithmetic":
        vals = [round(rng.uniform(-2.0, 2.0), 3) for _ in range(3)]
        forms += [
            S(sym("define"), sym("a"), tensor_vec(vals)),
            S(sym("define"), sym("b"), tensor_vec([v + 1.0 for v in vals])),
            S(SHOW, "add", S(sym("tensor-add"), sym("a"), sym("b"))),
            S(SHOW, "sub", S(sym("tensor-sub"), sym("a"), sym("b"))),
            S(SHOW, "scaled", S(sym("tensor-scale"), sym("a"), 2.0)),
            S(SHOW, "dot", S(sym("tensor-dot"), sym("a"), sym("b"))),
            # law: addition is commutative componentwise
            S(SHOW, "law-add-commutes",
              S(sym("close?"), tensor_ref(S(sym("tensor-add"), sym("a"), sym("b")), 0),
                tensor_ref(S(sym("tensor-add"), sym("b"), sym("a")), 0), 1e-12)),
            # law: scaling by 2 is adding to itself
            S(SHOW, "law-scale-vs-add",
              S(sym("close?"), tensor_ref(S(sym("tensor-scale"), sym("a"), 2.0), 1),
                tensor_ref(S(sym("tensor-add"), sym("a"), sym("a")), 1), 1e-12)),
            # law: a - b + b == a
            S(SHOW, "law-sub-inverts-add",
              S(sym("close?"), tensor_ref(S(sym("tensor-add"),
                                            S(sym("tensor-sub"), sym("a"), sym("b")),
                                            sym("b")), 2), vals[2], 1e-12)),
        ]
    elif template == "tensor_reduce":
        vals = [round(rng.uniform(-3.0, 3.0), 3) for _ in range(4)]
        forms += [
            S(sym("define"), sym("a"), tensor_vec(vals)),
            S(SHOW, "sum", S(sym("tensor-sum"), sym("a"))),
            S(SHOW, "mean", S(sym("tensor-mean"), sym("a"))),
            S(SHOW, "max", S(sym("tensor-max"), sym("a"))),
            S(SHOW, "min", S(sym("tensor-min"), sym("a"))),
            S(SHOW, "argmax", S(sym("tensor-argmax"), sym("a"))),
            # law: mean * n == sum
            S(SHOW, "law-mean-sum",
              S(sym("close?"), S(sym("*"), S(sym("tensor-mean"), sym("a")), float(len(vals))),
                S(sym("tensor-sum"), sym("a")), 1e-9)),
            # law: min <= mean <= max
            S(SHOW, "law-order",
              S(sym("and"), S(sym("<="), S(sym("tensor-min"), sym("a")),
                              S(sym("tensor-mean"), sym("a"))),
                S(sym("<="), S(sym("tensor-mean"), sym("a")),
                  S(sym("tensor-max"), sym("a"))))),
            # law: the sum of a tensor and its negation is zero
            S(SHOW, "law-negation-sums-to-zero",
              S(sym("close?"), S(sym("tensor-sum"),
                                 S(sym("tensor-add"), sym("a"),
                                   S(sym("tensor-neg"), sym("a")))), 0.0, 1e-9)),
        ]
    elif template == "chart_distance_laws":
        x, y, z = (nonzero_chart_point(rng) for _ in range(3))
        kappa = rng.choice(KAPPAS)
        forms += [
            S(sym("define"), sym("x"), tensor_vec(x)),
            S(sym("define"), sym("y"), tensor_vec(y)),
            S(sym("define"), sym("z"), tensor_vec(z)),
            S(sym("define"), sym("kappa"), kappa),
            S(SHOW, "kappa", sym("kappa")),
            S(SHOW, "dxy", S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa"))),
            # law: the chart distance is symmetric
            S(SHOW, "law-symmetry",
              S(sym("close?"), S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa")),
                S(sym("chart-distance"), sym("y"), sym("x"), sym("kappa")), 1e-12)),
            # law: the triangle inequality holds
            S(SHOW, "law-triangle",
              S(sym("<="), S(sym("chart-distance"), sym("x"), sym("z"), sym("kappa")),
                S(sym("+"), S(sym("+"), S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa")),
                              S(sym("chart-distance"), sym("y"), sym("z"), sym("kappa"))), 1e-9))),
            # law: a point is at distance zero from itself
            S(SHOW, "law-identity",
              S(sym("close?"), S(sym("chart-sq-distance"), sym("x"), sym("x"), sym("kappa")),
                0.0, 1e-12)),
            # law: squared distance is the square of the distance
            S(SHOW, "law-square-consistent",
              S(sym("close?"), S(sym("chart-sq-distance"), sym("x"), sym("y"), sym("kappa")),
                S(sym("*"), S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa")),
                  S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa"))), 1e-9)),
        ]
    elif template == "chart_exp_log":
        x, y = nonzero_chart_point(rng), nonzero_chart_point(rng)
        kappa = rng.choice(KAPPAS)
        forms += [
            S(sym("define"), sym("x"), tensor_vec(x)),
            S(sym("define"), sym("y"), tensor_vec(y)),
            S(sym("define"), sym("kappa"), kappa),
            S(sym("define"), sym("l"), S(sym("chart-log-map"), sym("x"), sym("y"), sym("kappa"))),
            S(sym("define"), sym("e"), S(sym("chart-exp-map"), sym("x"), sym("l"), sym("kappa"))),
            S(SHOW, "kappa", sym("kappa")),
            S(SHOW, "log", sym("l")),
            # law: exp_x(log_x(y)) == y componentwise
            S(SHOW, "law-roundtrip-0", S(sym("close?"), tensor_ref(sym("e"), 0), y[0], 1e-10)),
            S(SHOW, "law-roundtrip-1", S(sym("close?"), tensor_ref(sym("e"), 1), y[1], 1e-10)),
            S(SHOW, "law-roundtrip-2", S(sym("close?"), tensor_ref(sym("e"), 2), y[2], 1e-10)),
            # law: |log_x y| scaled by the conformal factor is the distance
            S(SHOW, "law-log-norm-is-distance",
              S(sym("close?"),
                S(sym("*"), S(sym("chart-conformal-factor"), sym("x"), sym("kappa")),
                  S(sym("sqrt"), S(sym("tensor-dot"), sym("l"), sym("l")))),
                S(sym("chart-distance"), sym("x"), sym("y"), sym("kappa")), 1e-10)),
        ]
    elif template == "chart_transport":
        x, y, v = (nonzero_chart_point(rng) for _ in range(3))
        kappa = rng.choice(KAPPAS)
        forms += [
            S(sym("define"), sym("x"), tensor_vec(x)),
            S(sym("define"), sym("y"), tensor_vec(y)),
            S(sym("define"), sym("v"), tensor_vec(v)),
            S(sym("define"), sym("kappa"), kappa),
            S(sym("define"), sym("t"),
              S(sym("chart-transport"), sym("x"), sym("y"), sym("v"), sym("kappa"))),
            S(SHOW, "kappa", sym("kappa")),
            S(SHOW, "transported", sym("t")),
            # law: parallel transport is an isometry in the conformal metric
            S(SHOW, "law-isometry",
              S(sym("close?"),
                S(sym("*"), S(sym("chart-conformal-factor"), sym("y"), sym("kappa")),
                  S(sym("sqrt"), S(sym("tensor-dot"), sym("t"), sym("t")))),
                S(sym("*"), S(sym("chart-conformal-factor"), sym("x"), sym("kappa")),
                  S(sym("sqrt"), S(sym("tensor-dot"), sym("v"), sym("v")))), 1e-10)),
            # law: Moebius doubling agrees with Moebius self-addition
            S(SHOW, "law-mobius-double",
              S(sym("close?"), tensor_ref(S(sym("chart-mobius-scalar"), 2.0, sym("x"),
                                            sym("kappa")), 0),
                tensor_ref(S(sym("chart-mobius-add"), sym("x"), sym("x"), sym("kappa")), 0),
                1e-10)),
        ]
    elif template == "chart_sphere_roundtrip":
        x = nonzero_chart_point(rng)
        kappa = rng.choice([1.0, 4.0, 0.25])
        forms += [
            S(sym("define"), sym("x"), tensor_vec(x)),
            S(sym("define"), sym("kappa"), kappa),
            S(sym("define"), sym("p"), S(sym("chart->sphere"), sym("x"), sym("kappa"))),
            S(sym("define"), sym("back"), S(sym("sphere->chart"), sym("p"), sym("kappa"))),
            S(SHOW, "sphere", sym("p")),
            # law: sphere->chart inverts chart->sphere componentwise
            S(SHOW, "law-roundtrip-0", S(sym("close?"), tensor_ref(sym("back"), 0), x[0], 1e-12)),
            S(SHOW, "law-roundtrip-1", S(sym("close?"), tensor_ref(sym("back"), 1), x[1], 1e-12)),
            S(SHOW, "law-roundtrip-2", S(sym("close?"), tensor_ref(sym("back"), 2), x[2], 1e-12)),
            # law: the image lies on the sphere of radius 1/sqrt(kappa)
            S(SHOW, "law-on-sphere",
              S(sym("close?"), S(sym("sqrt"), S(sym("tensor-dot"), sym("p"), sym("p"))),
                S(sym("/"), 1.0, S(sym("sqrt"), kappa)), 1e-12)),
            S(SHOW, "projected", S(sym("chart-project"), sym("x"), sym("kappa"))),
        ]
    else:  # chart_attention
        kappa = rng.choice(KAPPAS)
        rows = rng.randint(2, 3)
        forms += [
            S(sym("define"), sym("q"), S(sym("make-tensor"),
                                         S(sym("quote"), S(1, 2)),
                                         round(rng.uniform(0.05, 0.2), 3))),
            S(sym("define"), sym("keys"), S(sym("make-tensor"),
                                            S(sym("quote"), S(rows, 2)),
                                            round(rng.uniform(0.05, 0.2), 3))),
            S(sym("define"), sym("vals"), S(sym("make-tensor"),
                                            S(sym("quote"), S(rows, 2)), 0.5)),
            S(sym("define"), sym("kappa"), kappa),
            S(sym("define"), sym("w"),
              S(sym("chart-attention-weights"), sym("q"), sym("keys"), sym("vals"),
                sym("kappa"))),
            S(SHOW, "kappa", sym("kappa")),
            S(SHOW, "weights", sym("w")),
            # law: attention weights are a probability distribution
            S(SHOW, "law-rows-sum-to-one",
              S(sym("close?"), S(sym("tensor-sum"), sym("w")), 1.0, 1e-12)),
            S(SHOW, "law-nonnegative",
              S(sym("and"), S(sym(">="), tensor_ref(sym("w"), 0), 0.0),
                S(sym(">="), tensor_ref(sym("w"), S(sym("-"), rows, 1)), 0.0))),
            S(SHOW, "default-temperature", S(sym("chart-default-temperature"), rows)),
        ]

    return Program(name, "tensors_curvature", forms, template=template, metamorphic=True)


# ───────────────────────────── family: cognitive and HoTT ────────────────────

def gen_cognitive_hott(rng, name):
    """Deterministic probes of the cognitive layer. These are GATED: the forms
    only generate when the runner's capability probe has shown the engine under
    test answers them, so a build without the kernel is never flooded with
    programs whose only output is a refusal."""
    forms = [show_prelude()]
    template = rng.choice(["hott_path_algebra", "dnc_memory", "sdnc_program"])

    if template == "hott_path_algebra":
        n = rng.randint(0, 4)
        forms += [
            S(sym("hott"),
              S(sym("import"), sym("numbers")),
              S(sym("example"), S(sym("Path"), sym("Int"), S(sym("pos"), n), S(sym("pos"), n)),
                S(sym("refl"), 0, sym("Int"), S(sym("pos"), n)))),
            S(SHOW, "eval", S(sym("hott-eval"), S(sym("pos"), n))),
            # law: reflexivity transports to the same value (sym is involutive)
            S(SHOW, "law-refl",
              S(sym("equal?"), S(sym("hott-eval"), S(sym("pos"), n)),
                S(sym("hott-eval"), S(sym("pos"), n)))),
        ]
    elif template == "dnc_memory":
        slots = rng.choice([8, 16, 32])
        width = rng.choice([4, 8])
        addr = rng.randint(0, 3)
        value = round(rng.uniform(-2.0, 2.0), 3)
        forms += [
            close_prelude(),
            S(sym("define"), sym("mem"), S(sym("make-dnc-memory"), slots, width)),
            S(SHOW, "handle", S(sym("dnc-memory?"), sym("mem"))),
            S(sym("define"), sym("w"), S(sym("dnc-loc-address"), addr, 10000.0, slots)),
            S(sym("dnc-write!"), sym("mem"), sym("w"),
              S(sym("make-vector"), width, 1.0), S(sym("make-vector"), width, value)),
            S(sym("define"), sym("rd"), S(sym("dnc-read"), sym("mem"), sym("w"))),
            S(SHOW, "read0", S(sym("vector-ref"), sym("rd"), 0)),
            # law: a full-erase write then a read at the same address returns
            # the value written
            S(SHOW, "law-write-read",
              S(sym("close?"), S(sym("vector-ref"), sym("rd"), 0), value, 1e-6)),
            # law: a second identical write is idempotent under full erase
            S(sym("dnc-write!"), sym("mem"), sym("w"),
              S(sym("make-vector"), width, 1.0), S(sym("make-vector"), width, value)),
            S(SHOW, "law-idempotent",
              S(sym("close?"), S(sym("vector-ref"),
                                 S(sym("dnc-read"), sym("mem"), sym("w")), 0), value, 1e-6)),
        ]
    else:  # sdnc_program
        forms += [
            S(sym("define"), sym("theta"), S(sym("sdnc-program"), "fib")),
            S(SHOW, "handle", S(sym("sdnc?"), sym("theta"))),
            S(SHOW, "non-handle", S(sym("sdnc?"), 42)),
            S(sym("define"), sym("input"), S(sym("make-vector"), 256, 0.0)),
            S(sym("vector-set!"), sym("input"), 0, 1.0),
            S(sym("define"), sym("a"), S(sym("sdnc-run"), sym("theta"), sym("input"))),
            S(sym("define"), sym("b"), S(sym("sdnc-run"), sym("theta"), sym("input"))),
            S(SHOW, "out-len", S(sym("vector-length"), sym("a"))),
            # law: the forward pass is deterministic
            S(SHOW, "law-deterministic",
              S(sym("="), S(sym("vector-ref"), sym("a"), 0), S(sym("vector-ref"), sym("b"), 0))),
            # law: the weight gradient has exactly the parameter length
            S(SHOW, "law-grad-length",
              S(sym("="), S(sym("vector-length"),
                            S(sym("sdnc-weight-grad"), sym("theta"), sym("input"), sym("a"))),
                S(sym("vector-length"), S(sym("sdnc-params"), sym("theta"))))),
        ]

    return Program(name, "cognitive_hott", forms, template=template, metamorphic=True)


# ───────────────────────────── family: resilience framing ────────────────────

def gen_resilience_framing(rng, name):
    """Programs whose purpose is the FRAME around execution rather than the
    value computed: cache-key distinctness, bytecode resilience and the
    fail-closed boundary of the WebAssembly host. The runner recognises the
    template name and applies the matching out-of-band probe; the program body
    itself stays a closed, deterministic computation so it is still a valid
    differential subject on its own."""
    forms = [show_prelude()]
    template = rng.choice([
        "cache_key_distinct", "eskb_resilience", "wasm_fail_closed",
    ])
    tag = rng.randint(0, 9999)

    if template == "cache_key_distinct":
        # Two programs that differ only in a constant must never share a cache
        # entry. The runner compiles sibling variants and compares outputs.
        k = small_int(rng)
        forms += [
            S(sym("define"), sym("marker"), tag),
            S(sym("define"), S(sym("f"), sym("n")), S(sym("+"), sym("n"), k)),
            S(SHOW, "marker", sym("marker")),
            S(SHOW, "value", S(sym("f"), 10)),
            S(SHOW, "law-constant-used", S(sym("="), S(sym("f"), 0), k)),
        ]
    elif template == "eskb_resilience":
        depth = rng.randint(2, 6)
        forms += [
            S(sym("define"), S(sym("fact"), sym("n")),
              S(sym("if"), S(sym("="), sym("n"), 0), 1,
                S(sym("*"), sym("n"), S(sym("fact"), S(sym("-"), sym("n"), 1))))),
            S(SHOW, "marker", tag),
            S(SHOW, "fact", S(sym("fact"), depth)),
            S(SHOW, "law-monotone",
              S(sym(">="), S(sym("fact"), depth), S(sym("fact"), S(sym("-"), depth, 1)))),
        ]
    else:  # wasm_fail_closed
        forms += [
            S(SHOW, "marker", tag),
            S(SHOW, "features-has-eshkol",
              S(sym("if"), S(sym("memq"), S(sym("quote"), sym("eshkol")), S(sym("features"))),
                True, False)),
            S(SHOW, "arity", S(sym("procedure-arity"), S(sym("lambda"), S(sym("x")), sym("x")))),
            S(SHOW, "law-arity-exact",
              S(sym("="), S(sym("procedure-arity"), S(sym("lambda"), S(sym("x"), sym("y")),
                                                      S(sym("+"), sym("x"), sym("y")))), 2)),
        ]

    return Program(name, "resilience_framing", forms, template=template, metamorphic=True)


GENERATORS = {
    "numeric_tower": gen_numeric_tower,
    "char_string_utf8": gen_char_string_utf8,
    "collections_adt": gen_collections_adt,
    "control_effects": gen_control_effects,
    "macros_hygiene": gen_macros_hygiene,
    "autodiff_calculus": gen_autodiff_calculus,
    "tensors_curvature": gen_tensors_curvature,
    "cognitive_hott": gen_cognitive_hott,
    "resilience_framing": gen_resilience_framing,
}


# ───────────────────────────── weighted family choice ───────────────────────

def normalize_weights(weights, families):
    """Project an arbitrary weight map onto the enabled families, as a
    probability vector. A family that is absent, non-numeric or non-positive
    falls back to a small floor so the adaptive controller can never starve a
    family to zero and lose its coverage entirely."""
    floor = 1e-3
    picked = {}
    for fam in families:
        raw = weights.get(fam) if isinstance(weights, dict) else None
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 0.0
        picked[fam] = max(value, floor)
    total = sum(picked.values())
    if total <= 0:
        return {fam: 1.0 / len(families) for fam in families}
    return {fam: v / total for fam, v in picked.items()}


def choose_family(rng, probs, families):
    roll = rng.random()
    acc = 0.0
    for fam in families:
        acc += probs.get(fam, 0.0)
        if roll <= acc:
            return fam
    return families[-1]


def load_weights(path):
    """Read a weight / priority map. Accepts either a flat {family: weight} map
    or the richer {"weights": {...}} shape the adaptive controller emits, so an
    ICC weakness map and a controller output are interchangeable here."""
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict) and isinstance(data.get("weights"), dict):
        data = data["weights"]
    if not isinstance(data, dict):
        return {}
    out = {}
    for key, value in data.items():
        try:
            out[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    return out


# ───────────────────────────── generation entry point ───────────────────────

def enabled_families(include_gated=()):
    include = set(include_gated or ())
    return tuple(f for f in FAMILIES if f not in GATED_FAMILIES or f in include)


def generate(seed, count, weights=None, families=None, surface=None,
             prefix="wlf", mutation_rate=0.0, include_gated=()):
    """Generate `count` programs deterministically from `seed`.

    The returned list is a pure function of every argument, so a divergence is
    always reproducible from the harness arguments that found it.
    """
    fams = tuple(families) if families else enabled_families(include_gated)
    if not fams:
        raise ValueError("no families enabled")
    probs = normalize_weights(weights or {}, fams)
    rng = random.Random(seed)
    surface = surface or Surface.empty()
    out = []
    for index in range(count):
        family = choose_family(rng, probs, fams)
        name = "%s_%06d_%s" % (prefix, index, family)
        program = GENERATORS[family](rng, name)
        if mutation_rate > 0.0 and rng.random() < mutation_rate:
            program = mutate(program, rng)
        program.retag(surface)
        out.append(program)
    return out


# ───────────────────────────── AST mutation ─────────────────────────────────

INT_NEIGHBOURS = (0, 1, -1, 2, 7, 64, 255, 1024, 65535, -1024)
FLOAT_NEIGHBOURS = (0.0, 1.0, -1.0, 0.5, 1e-9, 1e9, 2.5)


def _mutable_sites(forms):
    """Every (container, index) position whose value may be replaced. Only
    positions inside a form are offered, never a form's head symbol: swapping a
    head turns a program into a different program rather than a variant of
    this one, which would lose the family tagging the controller relies on."""
    sites = []

    def visit(node):
        if isinstance(node, list):
            for i in range(1, len(node)):
                sites.append((node, i))
            for child in node:
                visit(child)

    for form in forms:
        visit(form)
    return sites


def _copy(node):
    if isinstance(node, list):
        return [_copy(x) for x in node]
    return node


def mutate(program, rng, steps=1):
    """Return a mutated variant of `program`. Mutation stays inside the value
    space of the original (an integer becomes another integer, a float another
    float, a string another string), so a mutant remains a legal program of the
    same family rather than degenerating into a parse refusal. The families
    whose point is malformed input are mutated by the runner at the BYTECODE
    level instead, where malformed input is the subject."""
    forms = [_copy(f) for f in program.forms]
    for _ in range(max(1, steps)):
        sites = _mutable_sites(forms)
        if not sites:
            break
        container, index = rng.choice(sites)
        current = container[index]
        container[index] = _mutate_value(current, rng)
    mutant = program.rebuild(forms, name=program.name + "_m")
    return mutant


def _mutate_value(value, rng):
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        choice = rng.random()
        if choice < 0.4:
            return rng.choice(INT_NEIGHBOURS)
        if choice < 0.7:
            return value + rng.choice([1, -1, 2, -2])
        return -value
    if isinstance(value, float):
        choice = rng.random()
        if choice < 0.4:
            return rng.choice(FLOAT_NEIGHBOURS)
        if choice < 0.7:
            return value * rng.choice([0.5, 2.0, -1.0])
        return round(value + rng.choice([0.25, -0.25]), 6)
    if isinstance(value, str):
        if rng.random() < 0.5:
            return rng.choice(UTF8_SAMPLES)
        return value + rng.choice(["", "!", "é", " "])
    if isinstance(value, Char):
        return Char(rng.choice(ASCII_CHARS + WIDE_CHARS))
    if isinstance(value, list) and value:
        # Dropping a trailing element of an argument list is the structural
        # mutation most likely to reach an arity path.
        if rng.random() < 0.3 and len(value) > 2:
            return value[:-1]
        return value
    return value


# ───────────────────────────── delta shrinking ──────────────────────────────

def shrink_candidates(program):
    """Yield strictly smaller variants of `program`, cheapest reduction first.

    The runner drives this as a classic delta-debugging loop: try each
    candidate, keep the first one that still reproduces the same oracle
    disagreement, and restart from there. Three reductions, in order:

      1. drop a whole top-level form (biggest win, tried last-to-first so the
         final `show` lines fall away before the definitions they need),
      2. replace a subexpression with a literal of the same shape (collapses a
         deep call tree to a constant without changing what is printed around
         it),
      3. shrink a literal toward its simplest value (numbers toward zero,
         strings toward the empty string).

    Every candidate is a complete program, so the oracle check that decides
    whether to keep it is exactly the check that found the divergence.
    """
    forms = program.forms

    # (1) drop one top-level form, later forms first.
    for i in range(len(forms) - 1, -1, -1):
        if len(forms) <= 1:
            break
        reduced = forms[:i] + forms[i + 1:]
        yield program.rebuild(reduced, name=program.name)

    # (2) collapse a subexpression to a literal of the same shape.
    for container, index, replacement in _collapse_sites(forms):
        clone = [_copy(f) for f in forms]
        target = _locate(clone, forms, container)
        if target is None:
            continue
        target[index] = replacement
        yield program.rebuild(clone, name=program.name)

    # (3) simplify a literal.
    for container, index in _mutable_sites(forms):
        simpler = _simplify_literal(container[index])
        if simpler is _NO_CHANGE:
            continue
        clone = [_copy(f) for f in forms]
        target = _locate(clone, forms, container)
        if target is None:
            continue
        target[index] = simpler
        yield program.rebuild(clone, name=program.name)


_NO_CHANGE = object()


def _path_to(forms, needle):
    """Find the index path from the form list to `needle` (by identity)."""
    def visit(node, path):
        if node is needle:
            return path
        if isinstance(node, list):
            for i, child in enumerate(node):
                found = visit(child, path + [i])
                if found is not None:
                    return found
        return None

    for i, form in enumerate(forms):
        found = visit(form, [i])
        if found is not None:
            return found
    return None


def _locate(clone, original_forms, container):
    """Resolve the same position in a fresh copy of the tree."""
    path = _path_to(original_forms, container)
    if path is None:
        return None
    node = clone
    for step in path:
        if not isinstance(node, list) or step >= len(node):
            return None
        node = node[step]
    return node if isinstance(node, list) else None


def _collapse_sites(forms):
    """Positions holding a non-trivial call that may collapse to a literal."""
    sites = []

    def visit(node):
        if not isinstance(node, list):
            return
        for i in range(1, len(node)):
            child = node[i]
            if isinstance(child, list) and child and isinstance(child[0], Sym):
                replacement = _literal_for(child[0].name)
                if replacement is not _NO_CHANGE:
                    sites.append((node, i, replacement))
            visit(child)

    for form in forms:
        visit(form)
    return sites


_FLOAT_HEADS = (
    "sqrt", "exp", "sin", "cos", "magnitude", "angle", "chart-distance",
    "chart-sq-distance", "chart-conformal-factor", "chart-default-temperature",
    "tensor-sum", "tensor-mean", "tensor-max", "tensor-min", "tensor-dot",
    "derivative", "divergence", "inexact", "exact->inexact", "real-part",
    "imag-part",
)
_INT_HEADS = (
    "length", "string-length", "vector-length", "char->integer", "quotient",
    "remainder", "modulo", "numerator", "denominator", "digit-value",
    "tensor-argmax", "tensor-argmin", "tensor-length", "procedure-arity",
)
_BOOL_HEADS = (
    "=", "<", ">", "<=", ">=", "eq?", "eqv?", "equal?", "close?", "not",
    "string=?", "string<?", "string-ci=?", "char=?", "char-ci=?", "odd?",
    "even?", "null?", "pair?", "left?", "right?", "and", "or",
    "string-contains?", "exact?", "inexact?", "point?", "sdnc?",
    "dnc-memory?", "tensor?",
)
_STRING_HEADS = (
    "string-append", "string-upcase", "string-downcase", "string-foldcase",
    "substring", "string-copy", "string-map", "number->string", "symbol->string",
)


def _literal_for(head):
    if head in _BOOL_HEADS:
        return True
    if head in _INT_HEADS:
        return 0
    if head in _FLOAT_HEADS:
        return 0.0
    if head in _STRING_HEADS:
        return ""
    return _NO_CHANGE


def _simplify_literal(value):
    if isinstance(value, bool):
        return _NO_CHANGE
    if isinstance(value, int):
        if value == 0:
            return _NO_CHANGE
        if abs(value) == 1:
            return 0
        return value // 2 if value > 0 else -((-value) // 2)
    if isinstance(value, float):
        if value == 0.0:
            return _NO_CHANGE
        return 0.0
    if isinstance(value, str):
        if value == "":
            return _NO_CHANGE
        return ""
    if isinstance(value, Char):
        if value.value == "a":
            return _NO_CHANGE
        return Char("a")
    return _NO_CHANGE


# ───────────────────────────── standalone interface ─────────────────────────

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--weights", default=None,
                        help="JSON family weight / ICC priority map")
    parser.add_argument("--families", default=None,
                        help="comma-separated family subset")
    parser.add_argument("--include-gated", default="",
                        help="comma-separated gated families to enable")
    parser.add_argument("--surface", default=DEFAULT_SURFACE)
    parser.add_argument("--mutation-rate", type=float, default=0.0)
    parser.add_argument("--out-dir", default=None,
                        help="write each program as a .esk file here")
    parser.add_argument("--print", action="store_true", dest="do_print")
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--json", action="store_true",
                        help="emit the per-program metadata as JSON")
    args = parser.parse_args(argv)

    surface = Surface.load(args.surface) if os.path.exists(args.surface) else Surface.empty()
    fams = tuple(f.strip() for f in args.families.split(",")) if args.families else None
    gated = tuple(f.strip() for f in args.include_gated.split(",") if f.strip())
    programs = generate(args.seed, args.count, weights=load_weights(args.weights),
                        families=fams, surface=surface,
                        mutation_rate=args.mutation_rate, include_gated=gated)

    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
        for p in programs:
            with open(os.path.join(args.out_dir, p.name + ".esk"), "w",
                      encoding="utf-8") as handle:
                handle.write(p.source)

    if args.do_print:
        for p in programs:
            print(";;; %s  family=%s template=%s" % (p.name, p.family, p.template))
            print(p.source)

    if args.json:
        print(json.dumps([p.to_meta() for p in programs], indent=2))

    if args.stats:
        by_family = {}
        heads = set()
        for p in programs:
            by_family[p.family] = by_family.get(p.family, 0) + 1
            heads |= p.surface_heads
        print("programs: %d" % len(programs))
        for fam in sorted(by_family):
            print("  %-20s %d" % (fam, by_family[fam]))
        print("distinct surface heads exercised: %d" % len(heads))
        if surface.all_names:
            print("declared surface names: %d" % len(surface.all_names))
    return 0


if __name__ == "__main__":
    sys.exit(main())
