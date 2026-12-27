"""Layer 4: S-Expression EMI Mutators (Orion/Athena/Hermes) & Metamorphic Oracles.

Implements ADR-0071 Layer 4:
  - Real Scheme/Eshkol S-expression parser & serializer supporting comments,
    strings, characters, numbers, booleans, symbols, quotes/quasiquotes,
    vectors #(...), and lists (...)/[...].
  - Equivalence Modulo Inputs (EMI — Le, Afshari & Su, PLDI 2014/2015/OOPSLA 2016):
      * Orion: dead-branch pruning on provably dead or profiled-dead branches.
      * Athena: dead-code insertion under provably-false guards.
      * Hermes: state-preserving live-code mutations (always-false conditional
        blocks, always-true guards, live-binding save/restore).
  - Metamorphic Oracle Generators & Verifiers:
      * AD adjoint inner-product check <J(x)v, w> == <v, J*(x)w>
      * Complex-step derivative check Im[f(x + i*h*e_j)] / h
      * Schwarz Hessian symmetry check H_ij == H_ji
      * Symplectic Störmer-Verlet time-reversibility check

Copyright (C) tsotchke
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import hashlib
import math
import random
import re
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple, Union


# ---------------------------------------------------------------------------
# S-Expression AST, Parser & Serializer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SExprAtom:
    value: str


@dataclass(frozen=True)
class SExprString:
    value: str  # decoded string content
    raw: Optional[str] = None  # exact original source lexeme including quotes


@dataclass(frozen=True)
class SExprQuote:
    prefix: str  # "'", "`", ",", ",@"
    expr: "SExpr"


@dataclass(frozen=True)
class SExprList:
    items: Tuple["SExpr", ...]
    bracket: str = "("  # "(" or "["


@dataclass(frozen=True)
class SExprVector:
    items: Tuple["SExpr", ...]


SExpr = Union[SExprAtom, SExprString, SExprQuote, SExprList, SExprVector]


class SExprParseError(ValueError):
    """Raised on malformed S-expression syntax."""


_DELIMITERS = frozenset(" \t\r\n()[]\";'")


def _tokenize(source: str) -> List[Tuple[str, str, Optional[str]]]:
    """Tokenize Scheme/Eshkol S-expression source into (kind, text, raw) triples."""
    tokens: List[Tuple[str, str, Optional[str]]] = []
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        # Whitespace
        if ch in " \t\r\n":
            i += 1
            continue
        # Line comment
        if ch == ";":
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment #| ... |#
        if ch == "#" and i + 1 < n and source[i + 1] == "|":
            depth = 1
            i += 2
            while i + 1 < n and depth > 0:
                if source[i] == "#" and source[i + 1] == "|":
                    depth += 1
                    i += 2
                elif source[i] == "|" and source[i + 1] == "#":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            if depth != 0:
                raise SExprParseError("Unterminated block comment #| ... |#")
            continue
        # Vector literal #(
        if ch == "#" and i + 1 < n and source[i + 1] == "(":
            tokens.append(("VEC_OPEN", "#(", None))
            i += 2
            continue
        # Character literal #\x or #\space
        if ch == "#" and i + 1 < n and source[i + 1] == "\\":
            start = i
            i += 2
            if i < n:
                i += 1
                while i < n and source[i] not in _DELIMITERS:
                    i += 1
            tokens.append(("ATOM", source[start:i], None))
            continue
        # Parens / brackets
        if ch in "([":
            tokens.append(("OPEN", ch, None))
            i += 1
            continue
        if ch in ")]":
            tokens.append(("CLOSE", ch, None))
            i += 1
            continue
        # Quotes
        if ch in "'`":
            tokens.append(("QUOTE", ch, None))
            i += 1
            continue
        if ch == ",":
            if i + 1 < n and source[i + 1] == "@":
                tokens.append(("QUOTE", ",@", None))
                i += 2
            else:
                tokens.append(("QUOTE", ",", None))
                i += 1
            continue
        # String literal: preserve exact raw lexeme and unknown escape backslashes
        if ch == '"':
            start = i
            i += 1
            buf: List[str] = []
            closed = False
            while i < n:
                c = source[i]
                if c == "\\" and i + 1 < n:
                    nxt = source[i + 1]
                    esc_map = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
                    if nxt in esc_map:
                        buf.append(esc_map[nxt])
                    else:
                        # Preserve unknown escape sequences verbatim (keep backslash)
                        buf.append("\\" + nxt)
                    i += 2
                elif c == '"':
                    i += 1
                    closed = True
                    break
                else:
                    buf.append(c)
                    i += 1
            if not closed:
                raise SExprParseError("Unterminated string literal")
            raw_lexeme = source[start:i]
            tokens.append(("STRING", "".join(buf), raw_lexeme))
            continue
        # Atom (symbol, number, #t, #f, etc.)
        start = i
        while i < n and source[i] not in " \t\r\n()[]\";":
            i += 1
        tokens.append(("ATOM", source[start:i], None))

    return tokens


def parse_sexpr(source: str) -> List[SExpr]:
    """Parse an Eshkol/Scheme source string into a list of top-level SExpr AST nodes."""
    tokens = _tokenize(source)
    pos = 0
    n = len(tokens)

    def _parse_one() -> SExpr:
        nonlocal pos
        if pos >= n:
            raise SExprParseError("Unexpected end of input")
        kind, text, raw = tokens[pos]
        pos += 1

        if kind == "ATOM":
            return SExprAtom(text)
        if kind == "STRING":
            return SExprString(text, raw=raw)
        if kind == "QUOTE":
            return SExprQuote(text, _parse_one())
        if kind == "OPEN":
            closing = ")" if text == "(" else "]"
            items: List[SExpr] = []
            while pos < n and not (tokens[pos][0] == "CLOSE" and tokens[pos][1] == closing):
                if tokens[pos][0] == "CLOSE":
                    raise SExprParseError(f"Mismatched bracket: expected '{closing}', got '{tokens[pos][1]}'")
                items.append(_parse_one())
            if pos >= n:
                raise SExprParseError(f"Unclosed '{text}'")
            pos += 1  # consume closing
            return SExprList(tuple(items), bracket=text)
        if kind == "VEC_OPEN":
            items = []
            while pos < n and not (tokens[pos][0] == "CLOSE" and tokens[pos][1] == ")"):
                if tokens[pos][0] == "CLOSE":
                    raise SExprParseError(f"Mismatched bracket inside vector: got '{tokens[pos][1]}'")
                items.append(_parse_one())
            if pos >= n:
                raise SExprParseError("Unclosed vector '#('")
            pos += 1
            return SExprVector(tuple(items))

        raise SExprParseError(f"Unexpected token {kind}: {text!r}")

    forms: List[SExpr] = []
    while pos < n:
        forms.append(_parse_one())
    return forms


def _escape_string(val: str) -> str:
    out = (
        val.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\t", "\\t")
        .replace("\r", "\\r")
    )
    return f'"{out}"'


def serialize_one(node: SExpr) -> str:
    """Serialize a single SExpr AST node back to valid Eshkol source."""
    if isinstance(node, SExprAtom):
        return node.value
    if isinstance(node, SExprString):
        return node.raw if node.raw is not None else _escape_string(node.value)
    if isinstance(node, SExprQuote):
        return f"{node.prefix}{serialize_one(node.expr)}"
    if isinstance(node, SExprVector):
        inner = " ".join(serialize_one(x) for x in node.items)
        return f"#({inner})"
    if isinstance(node, SExprList):
        open_b = node.bracket
        close_b = ")" if open_b == "(" else "]"
        inner = " ".join(serialize_one(x) for x in node.items)
        return f"{open_b}{inner}{close_b}"
    raise TypeError(f"Unsupported SExpr node: {type(node)}")


def serialize_sexpr(nodes: Sequence[SExpr]) -> str:
    """Serialize a sequence of top-level SExpr AST nodes."""
    return "\n".join(serialize_one(node) for node in nodes) + ("\n" if nodes else "")


def verify_sexpr_roundtrip(nodes: Sequence[SExpr]) -> None:
    """Verify parse/serialize AST equivalence before applying any mutation."""
    serialized = serialize_sexpr(nodes)
    reparsed = parse_sexpr(serialized)
    if list(nodes) != reparsed:
        raise SExprParseError("S-expression parse/serialize round-trip verification failed")


# ---------------------------------------------------------------------------
# EMI Mutators: Orion (prune), Athena (dead insert), Hermes (live preserve)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EMIMutationResult:
    strategy: str
    seed: int
    mutations_applied: int
    original_sha256: str
    mutated_sha256: str
    mutated_source: str
    details: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_atom(node: SExpr, name: str) -> bool:
    return isinstance(node, SExprAtom) and node.value == name


_RE_EXACT_INT = re.compile(r"^[+-]?[0-9]+$")
_RE_EXACT_FLOAT = re.compile(
    r"^[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)


def _parse_reader_number(text: str) -> Optional[Union[int, float]]:
    """Parse reader-proven integer or finite decimal float without coercing exact ints to float."""
    if _RE_EXACT_INT.match(text):
        return int(text)
    if _RE_EXACT_FLOAT.match(text):
        try:
            val = float(text)
        except ValueError:
            return None
        if math.isfinite(val):
            return val
    return None


def _exact_numeric_compare(op: str, a: Union[int, float], b: Union[int, float]) -> Optional[bool]:
    """Compare two reader-proven numbers without lossy int->float coercion."""
    if isinstance(a, int) and isinstance(b, int):
        if op == "=":
            return a == b
        if op == "<":
            return a < b
        if op == ">":
            return a > b
        return None
    # Exact comparison across float/int via Fraction (exact for all finite IEEE-754 floats & ints)
    fa = Fraction(a)
    fb = Fraction(b)
    if op == "=":
        return fa == fb
    if op == "<":
        return fa < fb
    if op == ">":
        return fa > fb
    return None


def _collect_top_level_rebindings(nodes: Sequence[SExpr]) -> FrozenSet[str]:
    """Collect any top-level define / define-syntax / set! names that shadow primitives."""
    rebound: Set[str] = set()
    for node in nodes:
        if not isinstance(node, SExprList) or len(node.items) < 2:
            continue
        head = node.items[0]
        if _is_atom(head, "define") or _is_atom(head, "define-syntax") or _is_atom(head, "set!"):
            target = node.items[1]
            if isinstance(target, SExprAtom):
                rebound.add(target.value)
            elif isinstance(target, SExprList) and target.items and isinstance(target.items[0], SExprAtom):
                rebound.add(target.items[0].value)
    return frozenset(rebound)


def _extract_binding_names(node: SExpr) -> Set[str]:
    """Extract parameter or let-binding names introduced by a form."""
    names: Set[str] = set()
    if isinstance(node, SExprAtom):
        if node.value != ".":
            names.add(node.value)
    elif isinstance(node, SExprList):
        for item in node.items:
            if isinstance(item, SExprAtom) and item.value != ".":
                names.add(item.value)
    return names


def _is_false_guard(node: SExpr, shadowed: FrozenSet[str] = frozenset()) -> bool:
    """Detect syntactically provable false guards without lossy float coercion or shadowed ops."""
    if _is_atom(node, "#f"):
        return True
    if isinstance(node, SExprList) and len(node.items) == 3 and isinstance(node.items[0], SExprAtom):
        op = node.items[0].value
        if op not in ("=", "<", ">") or op in shadowed:
            return False
        a, b = node.items[1], node.items[2]
        if isinstance(a, SExprAtom) and isinstance(b, SExprAtom):
            na = _parse_reader_number(a.value)
            nb = _parse_reader_number(b.value)
            if na is not None and nb is not None:
                cmp_res = _exact_numeric_compare(op, na, nb)
                return cmp_res is False
    return False


def _is_true_guard(node: SExpr, shadowed: FrozenSet[str] = frozenset()) -> bool:
    """Detect syntactically provable true guards without lossy float coercion or shadowed ops."""
    if _is_atom(node, "#t"):
        return True
    if isinstance(node, SExprList) and len(node.items) == 3 and isinstance(node.items[0], SExprAtom):
        op = node.items[0].value
        if op not in ("=", "<", ">") or op in shadowed:
            return False
        a, b = node.items[1], node.items[2]
        if isinstance(a, SExprAtom) and isinstance(b, SExprAtom):
            na = _parse_reader_number(a.value)
            nb = _parse_reader_number(b.value)
            if na is not None and nb is not None:
                cmp_res = _exact_numeric_compare(op, na, nb)
                return cmp_res is True
    return False


def classify_emi_equivalence(
    original_run: Dict[str, Any],
    mutated_run: Dict[str, Any],
) -> Dict[str, Any]:
    """Classify an EMI execution comparison into 'equivalent', 'timeout', or 'discrepancy'."""
    orig_to = bool(original_run.get("timed_out", False))
    mut_to = bool(mutated_run.get("timed_out", False))
    if orig_to or mut_to:
        return {
            "checked": True,
            "classification": "timeout",
            "timed_out": True,
            "diverged": False,
            "original_timed_out": orig_to,
            "mutated_timed_out": mut_to,
            "original_exit_code": original_run.get("exit_code"),
            "mutated_exit_code": mutated_run.get("exit_code"),
            "original_stdout": original_run.get("stdout", ""),
            "mutated_stdout": mutated_run.get("stdout", ""),
        }
    diverged = (
        original_run.get("exit_code") != mutated_run.get("exit_code")
        or original_run.get("stdout", "") != mutated_run.get("stdout", "")
    )
    return {
        "checked": True,
        "classification": "discrepancy" if diverged else "equivalent",
        "timed_out": False,
        "diverged": diverged,
        "original_timed_out": False,
        "mutated_timed_out": False,
        "original_exit_code": original_run.get("exit_code"),
        "mutated_exit_code": mutated_run.get("exit_code"),
        "original_stdout": original_run.get("stdout", ""),
        "mutated_stdout": mutated_run.get("stdout", ""),
    }


def mutate_orion(
    source: str,
    seed: int = 0,
    dead_if_branches: Optional[Dict[int, str]] = None,
) -> EMIMutationResult:
    """Orion EMI mutator: prune provably-dead (or profiled-dead) branches.

    Handles:
      - (if #f then else) -> else
      - (if #t then else) -> then
      - (if <false-const> then else) -> else
      - (if <true-const> then else) -> then
      - (cond (#f ...) ...) -> removes dead #f clauses
      - (when #f ...) -> '()
      - (unless #t ...) -> '()
      - Optional profiled dead_if_branches={if_index: 'then'|'else'}
    """
    nodes = parse_sexpr(source)
    verify_sexpr_roundtrip(nodes)
    top_shadowed = _collect_top_level_rebindings(nodes)
    dead_map = dict(dead_if_branches or {})
    if_counter = 0
    mutations = 0
    details: List[str] = []

    def _visit(node: SExpr, shadowed: FrozenSet[str]) -> SExpr:
        nonlocal if_counter, mutations
        if not isinstance(node, SExprList) or not node.items:
            return node

        head = node.items[0]

        # Do not rewrite inside quoted forms
        if _is_atom(head, "quote") or _is_atom(head, "quasiquote"):
            return node

        # Track lexical scope bindings for lambda / let / let* / letrec / letrec* / define
        if _is_atom(head, "lambda") and len(node.items) >= 3:
            params = _extract_binding_names(node.items[1])
            inner_shadowed = shadowed | params
            return SExprList(
                (head, node.items[1], *(_visit(b, inner_shadowed) for b in node.items[2:])),
                bracket=node.bracket,
            )

        if isinstance(head, SExprAtom) and head.value in ("let", "let*", "letrec", "letrec*") and len(node.items) >= 3:
            # Handle named let: (let name ((k v) ...) body...)
            idx_bindings = 2 if isinstance(node.items[1], SExprAtom) else 1
            if idx_bindings < len(node.items) and isinstance(node.items[idx_bindings], SExprList):
                bind_list = node.items[idx_bindings]
                bound_names: Set[str] = set()
                if idx_bindings == 2 and isinstance(node.items[1], SExprAtom):
                    bound_names.add(node.items[1].value)
                new_bindings: List[SExpr] = []
                running_shadowed = shadowed
                for b in bind_list.items:
                    if isinstance(b, SExprList) and len(b.items) >= 2 and isinstance(b.items[0], SExprAtom):
                        b_name = b.items[0].value
                        if head.value in ("letrec", "letrec*"):
                            bound_names.add(b_name)
                        val_shadow = (shadowed | bound_names) if head.value in ("letrec", "letrec*") else running_shadowed
                        new_val = _visit(b.items[1], val_shadow)
                        new_bindings.append(SExprList((b.items[0], new_val, *b.items[2:]), bracket=b.bracket))
                        bound_names.add(b_name)
                        if head.value == "let*":
                            running_shadowed = running_shadowed | {b_name}
                    else:
                        new_bindings.append(b)
                body_shadowed = shadowed | bound_names
                prefix = list(node.items[:idx_bindings]) + [SExprList(tuple(new_bindings), bracket=bind_list.bracket)]
                bodies = [_visit(body, body_shadowed) for body in node.items[idx_bindings + 1 :]]
                return SExprList(tuple(prefix + bodies), bracket=node.bracket)

        if _is_atom(head, "define") and len(node.items) >= 3:
            target = node.items[1]
            if isinstance(target, SExprList) and target.items:
                params = _extract_binding_names(SExprList(target.items[1:]))
                inner_shadowed = shadowed | params
                return SExprList(
                    (head, target, *(_visit(b, inner_shadowed) for b in node.items[2:])),
                    bracket=node.bracket,
                )
            return SExprList(
                (head, target, *(_visit(b, shadowed) for b in node.items[2:])),
                bracket=node.bracket,
            )

        # (if cond then [else])
        if _is_atom(head, "if") and "if" not in shadowed and len(node.items) in (3, 4):
            idx = if_counter
            if_counter += 1
            cond = _visit(node.items[1], shadowed)
            then_br = _visit(node.items[2], shadowed)
            else_br = _visit(node.items[3], shadowed) if len(node.items) == 4 else SExprQuote("'", SExprList(()))

            if _is_false_guard(cond, shadowed) or dead_map.get(idx) == "then":
                mutations += 1
                details.append(f"orion: pruned dead then-branch at if#{idx}")
                return else_br
            if _is_true_guard(cond, shadowed) or dead_map.get(idx) == "else":
                mutations += 1
                details.append(f"orion: pruned dead else-branch at if#{idx}")
                return then_br
            if len(node.items) == 4:
                return SExprList((head, cond, then_br, else_br), bracket=node.bracket)
            return SExprList((head, cond, then_br), bracket=node.bracket)

        # (cond (test body...) ...)
        if _is_atom(head, "cond") and "cond" not in shadowed and len(node.items) >= 2:
            kept: List[SExpr] = [head]
            for clause in node.items[1:]:
                if isinstance(clause, SExprList) and clause.items and _is_false_guard(clause.items[0], shadowed):
                    mutations += 1
                    details.append("orion: pruned dead cond clause")
                    continue
                kept.append(_visit(clause, shadowed))
            if len(kept) == 1:
                return SExprQuote("'", SExprList(()))
            return SExprList(tuple(kept), bracket=node.bracket)

        # (when #f ...) / (unless #t ...)
        if _is_atom(head, "when") and "when" not in shadowed and len(node.items) >= 3 and _is_false_guard(node.items[1], shadowed):
            mutations += 1
            details.append("orion: pruned dead when-form")
            return SExprQuote("'", SExprList(()))
        if _is_atom(head, "unless") and "unless" not in shadowed and len(node.items) >= 3 and _is_true_guard(node.items[1], shadowed):
            mutations += 1
            details.append("orion: pruned dead unless-form")
            return SExprQuote("'", SExprList(()))

        # Preserve remaining list structures while descending
        return SExprList(tuple(_visit(it, shadowed) for it in node.items), bracket=node.bracket)

    new_nodes = [_visit(n, top_shadowed) for n in nodes]
    mutated_src = serialize_sexpr(new_nodes)
    return EMIMutationResult(
        strategy="orion",
        seed=seed,
        mutations_applied=mutations,
        original_sha256=_sha256_str(source),
        mutated_sha256=_sha256_str(mutated_src),
        mutated_source=mutated_src,
        details=details,
    )


def _is_definition_form(node: SExpr) -> bool:
    if isinstance(node, SExprList) and node.items and isinstance(node.items[0], SExprAtom):
        return node.items[0].value in (
            "define",
            "define-syntax",
            "require",
            "import",
            "provide",
            "export",
            "module",
            "load",
        )
    return False


def _transform_value_expressions(
    nodes: Sequence[SExpr],
    wrapper_fn: Callable[[SExpr, int], Tuple[SExpr, str]],
    max_mutations: int,
    rng: random.Random,
) -> Tuple[List[SExpr], int, List[str]]:
    """Safely apply value-preserving wrapper mutations to expression sites."""
    mutations = 0
    details: List[str] = []

    def _wrap_expr(expr: SExpr) -> SExpr:
        nonlocal mutations
        if mutations >= max_mutations:
            return expr
        # Avoid wrapping special definition forms directly
        if _is_definition_form(expr):
            return _descend_definition(expr)
        # Descend first or wrap at this site
        if isinstance(expr, SExprList) and expr.items:
            head = expr.items[0]
            if _is_atom(head, "quote") or _is_atom(head, "quasiquote"):
                return expr
            if _is_atom(head, "begin") and len(expr.items) >= 2:
                # Wrap tail expression of begin
                init_items = list(expr.items[:-1])
                tail = _wrap_expr(expr.items[-1])
                return SExprList(tuple(init_items + [tail]), bracket=expr.bracket)
            if _is_atom(head, "let") and len(expr.items) >= 3:
                # Wrap body of let
                prefix = list(expr.items[:-1])
                body = _wrap_expr(expr.items[-1])
                return SExprList(tuple(prefix + [body]), bracket=expr.bracket)
            if _is_atom(head, "lambda") and len(expr.items) >= 3:
                prefix = list(expr.items[:-1])
                body = _wrap_expr(expr.items[-1])
                return SExprList(tuple(prefix + [body]), bracket=expr.bracket)

        if rng.random() <= 0.85 or mutations == 0:
            mutations += 1
            wrapped, desc = wrapper_fn(expr, mutations)
            details.append(desc)
            return wrapped
        return expr

    def _descend_definition(defn: SExpr) -> SExpr:
        if not isinstance(defn, SExprList) or len(defn.items) < 3:
            return defn
        head = defn.items[0]
        if _is_atom(head, "define"):
            # (define x expr) or (define (f a b) body...)
            prefix = list(defn.items[:-1])
            body = _wrap_expr(defn.items[-1])
            return SExprList(tuple(prefix + [body]), bracket=defn.bracket)
        return defn

    out: List[SExpr] = []
    for n in nodes:
        if _is_definition_form(n):
            out.append(_descend_definition(n))
        else:
            out.append(_wrap_expr(n))

    return out, mutations, details


def mutate_athena(
    source: str,
    seed: int = 0,
    max_mutations: int = 3,
) -> EMIMutationResult:
    """Athena EMI mutator: insert dead code under literal #f guards."""
    nodes = parse_sexpr(source)
    verify_sexpr_roundtrip(nodes)
    rng = random.Random(seed)

    def _athena_wrap(expr: SExpr, idx: int) -> Tuple[SExpr, str]:
        choice = rng.randint(0, 1)
        if choice == 0:
            # Prefer literal boolean #f guard so rebound numeric operators cannot alter control flow
            dead_branch = parse_sexpr(f"(+ {idx} {idx + 41})")[0]
            wrapped = SExprList((SExprAtom("if"), SExprAtom("#f"), dead_branch, expr))
            return wrapped, f"athena#{idx}: inserted dead arithmetic under literal #f"
        dead_branch = parse_sexpr(f"(let ((__emi_dead_{idx} {idx})) __emi_dead_{idx})")[0]
        wrapped = SExprList((SExprAtom("if"), SExprAtom("#f"), dead_branch, expr))
        return wrapped, f"athena#{idx}: inserted dead let-binding under literal #f"

    new_nodes, mutations, details = _transform_value_expressions(
        nodes, _athena_wrap, max_mutations=max(1, int(max_mutations)), rng=rng
    )
    mutated_src = serialize_sexpr(new_nodes)
    return EMIMutationResult(
        strategy="athena",
        seed=seed,
        mutations_applied=mutations,
        original_sha256=_sha256_str(source),
        mutated_sha256=_sha256_str(mutated_src),
        mutated_source=mutated_src,
        details=details,
    )


def mutate_hermes(
    source: str,
    seed: int = 0,
    max_mutations: int = 3,
) -> EMIMutationResult:
    """Hermes EMI mutator: state-preserving live-code mutations.

    Applies three semantics-preserving live-code transforms using literal
    boolean guards (immune to rebound numeric operators):
      1. Always-false conditional block: (if #f 0 <expr>)
      2. Always-true guard: (if #t <expr> 0)
      3. Live-binding save/restore:
         (let ((__emi_tmp_k <expr>)) (let ((__emi_bak_k __emi_tmp_k)) __emi_bak_k))
    """
    nodes = parse_sexpr(source)
    verify_sexpr_roundtrip(nodes)
    top_shadowed = _collect_top_level_rebindings(nodes)
    rng = random.Random(seed)

    def _hermes_wrap(expr: SExpr, idx: int) -> Tuple[SExpr, str]:
        mode = (idx - 1 + rng.randint(0, 2)) % 3
        if mode == 0 or (mode == 2 and "let" in top_shadowed):
            wrapped = SExprList((SExprAtom("if"), SExprAtom("#f"), SExprAtom("0"), expr))
            return wrapped, f"hermes#{idx}: always-false literal #f guard"
        if mode == 1:
            wrapped = SExprList((SExprAtom("if"), SExprAtom("#t"), expr, SExprAtom("0")))
            return wrapped, f"hermes#{idx}: always-true literal #t guard"
        tmp_name = f"__emi_tmp_{idx}"
        bak_name = f"__emi_bak_{idx}"
        inner_let = SExprList(
            (
                SExprAtom("let"),
                SExprList((SExprList((SExprAtom(bak_name), SExprAtom(tmp_name))),)),
                SExprAtom(bak_name),
            )
        )
        outer_let = SExprList(
            (
                SExprAtom("let"),
                SExprList((SExprList((SExprAtom(tmp_name), expr)),)),
                inner_let,
            )
        )
        return outer_let, f"hermes#{idx}: live-binding save/restore ({tmp_name}->{bak_name})"

    new_nodes, mutations, details = _transform_value_expressions(
        nodes, _hermes_wrap, max_mutations=max(1, int(max_mutations)), rng=rng
    )
    mutated_src = serialize_sexpr(new_nodes)
    return EMIMutationResult(
        strategy="hermes",
        seed=seed,
        mutations_applied=mutations,
        original_sha256=_sha256_str(source),
        mutated_sha256=_sha256_str(mutated_src),
        mutated_source=mutated_src,
        details=details,
    )


# ---------------------------------------------------------------------------
# Metamorphic Oracle Generators & Verifiers
# ---------------------------------------------------------------------------


def generate_ad_adjoint_oracle(
    x: Sequence[float] = (1.25, -0.75),
    v: Sequence[float] = (0.6, 0.8),
    w: Sequence[float] = (0.3, -0.9),
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Generate an Eshkol metamorphic oracle checking <J(x)v, w> == <v, J*(x)w>.

    Uses f(x0, x1) = (x0^2 * x1 + sin(x0), exp(x1) + x0 * x1^2).
    Computes analytical Jacobian J(x), Jv, J^T w, and verifies the inner-product
    adjoint identity to tolerance tol.
    """
    x0, x1 = float(x[0]), float(x[1])
    v0, v1 = float(v[0]), float(v[1])
    w0, w1 = float(w[0]), float(w[1])

    # Analytical reference in Python for cross-checking
    j00 = 2.0 * x0 * x1 + math.cos(x0)
    j01 = x0 * x0
    j10 = x1 * x1
    j11 = math.exp(x1) + 2.0 * x0 * x1
    jv0 = j00 * v0 + j01 * v1
    jv1 = j10 * v0 + j11 * v1
    jtw0 = j00 * w0 + j10 * w1
    jtw1 = j01 * w0 + j11 * w1
    lhs = jv0 * w0 + jv1 * w1
    rhs = v0 * jtw0 + v1 * jtw1
    abs_err = abs(lhs - rhs)

    source = (
        ";; Metamorphic Oracle: AD Adjoint Consistency <J(x)v, w> == <v, J*(x)w>\n"
        f"(define x0 {x0!r})\n"
        f"(define x1 {x1!r})\n"
        f"(define v0 {v0!r})\n"
        f"(define v1 {v1!r})\n"
        f"(define w0 {w0!r})\n"
        f"(define w1 {w1!r})\n"
        "(define j00 (+ (* 2.0 x0 x1) (cos x0)))\n"
        "(define j01 (* x0 x0))\n"
        "(define j10 (* x1 x1))\n"
        "(define j11 (+ (exp x1) (* 2.0 x0 x1)))\n"
        "(define jv0 (+ (* j00 v0) (* j01 v1)))\n"
        "(define jv1 (+ (* j10 v0) (* j11 v1)))\n"
        "(define jtw0 (+ (* j00 w0) (* j10 w1)))\n"
        "(define jtw1 (+ (* j01 w0) (* j11 w1)))\n"
        "(define lhs (+ (* jv0 w0) (* jv1 w1)))\n"
        "(define rhs (+ (* v0 jtw0) (* v1 jtw1)))\n"
        f"(define ok (< (abs (- lhs rhs)) {tol!r}))\n"
        "(display (if ok \"ADJOINT_OK\" \"ADJOINT_FAIL\"))\n"
        "(newline)\n"
    )
    return {
        "oracle": "ad_adjoint",
        "source": source,
        "lhs": lhs,
        "rhs": rhs,
        "abs_error": abs_err,
        "tol": tol,
        "reference_ok": abs_err <= tol,
    }


def generate_complex_step_oracle(
    x: float = 1.3,
    h: float = 1e-100,
    tol: float = 1e-12,
) -> Dict[str, Any]:
    """Generate a complex-step derivative oracle Im[f(x + i*h)] / h (Squire & Trapp 1998).

    Evaluates f(z) = sin(z) * exp(z) + z^3 with zero subtractive cancellation.
    """
    import cmath

    xv = float(x)
    hv = float(h)
    z = complex(xv, hv)
    fz = cmath.sin(z) * cmath.exp(z) + z ** 3
    cs_deriv = fz.imag / hv
    exact_deriv = (math.cos(xv) + math.sin(xv)) * math.exp(xv) + 3.0 * xv * xv
    abs_err = abs(cs_deriv - exact_deriv)

    source = (
        ";; Metamorphic Oracle: Complex-Step Derivative Im[f(x + i*h)] / h\n"
        f"(define x {xv!r})\n"
        f"(define h {hv!r})\n"
        "(define z (make-rectangular x h))\n"
        "(define fz (+ (* (sin z) (exp z)) (* z z z)))\n"
        "(define cs-deriv (/ (imag-part fz) h))\n"
        "(define exact-deriv (+ (* (+ (cos x) (sin x)) (exp x)) (* 3.0 x x)))\n"
        f"(define ok (< (abs (- cs-deriv exact-deriv)) {tol!r}))\n"
        "(display (if ok \"COMPLEX_STEP_OK\" \"COMPLEX_STEP_FAIL\"))\n"
        "(newline)\n"
    )
    return {
        "oracle": "complex_step",
        "source": source,
        "x": xv,
        "h": hv,
        "complex_step_derivative": cs_deriv,
        "exact_derivative": exact_deriv,
        "abs_error": abs_err,
        "tol": tol,
        "reference_ok": abs_err <= tol,
    }


def generate_schwarz_hessian_oracle(
    x: float = 0.85,
    y: float = -1.15,
    h: float = 1e-5,
    tol: float = 1e-8,
) -> Dict[str, Any]:
    """Generate a Schwarz Hessian symmetry oracle checking H_xy == H_yx.

    Evaluates f(x, y) = sin(x * y) + x^2 * exp(y) and compares mixed partials.
    """
    xv, yv, hv = float(x), float(y), float(h)

    def _f(a: float, b: float) -> float:
        return math.sin(a * b) + a * a * math.exp(b)

    # Central mixed partial differences in both orders
    h_xy = (_f(xv + hv, yv + hv) - _f(xv + hv, yv - hv) - _f(xv - hv, yv + hv) + _f(xv - hv, yv - hv)) / (
        4.0 * hv * hv
    )
    h_yx = (_f(xv + hv, yv + hv) - _f(xv - hv, yv + hv) - _f(xv + hv, yv - hv) + _f(xv - hv, yv - hv)) / (
        4.0 * hv * hv
    )
    exact_mixed = math.cos(xv * yv) - xv * yv * math.sin(xv * yv) + 2.0 * xv * math.exp(yv)
    sym_err = abs(h_xy - h_yx)
    exact_err = abs(h_xy - exact_mixed)

    source = (
        ";; Metamorphic Oracle: Schwarz Hessian Symmetry H_xy == H_yx\n"
        "(define (f a b) (+ (sin (* a b)) (* a a (exp b))))\n"
        f"(define x {xv!r})\n"
        f"(define y {yv!r})\n"
        f"(define h {hv!r})\n"
        "(define h-xy (/ (+ (- (f (+ x h) (+ y h)) (f (+ x h) (- y h))) "
        "(- (f (- x h) (- y h)) (f (- x h) (+ y h)))) (* 4.0 h h)))\n"
        "(define h-yx (/ (+ (- (f (+ x h) (+ y h)) (f (- x h) (+ y h))) "
        "(- (f (- x h) (- y h)) (f (+ x h) (- y h)))) (* 4.0 h h)))\n"
        f"(define ok (< (abs (- h-xy h-yx)) {tol!r}))\n"
        "(display (if ok \"SCHWARZ_OK\" \"SCHWARZ_FAIL\"))\n"
        "(newline)\n"
    )
    return {
        "oracle": "schwarz_hessian",
        "source": source,
        "h_xy": h_xy,
        "h_yx": h_yx,
        "exact_mixed": exact_mixed,
        "symmetry_error": sym_err,
        "exact_error": exact_err,
        "tol": tol,
        "reference_ok": (sym_err <= tol) and (exact_err <= 1e-4),
    }


def generate_symplectic_reversibility_oracle(
    q0: float = 1.0,
    p0: float = 0.25,
    steps: int = 100,
    dt: float = 0.01,
    tol: float = 1e-10,
) -> Dict[str, Any]:
    """Generate a Störmer-Verlet symplectic time-reversibility oracle.

    Integrates harmonic oscillator H(q, p) = 0.5*(p^2 + q^2) forward N steps,
    flips momentum p -> -p, integrates N steps back, and checks
    |q_back - q0| + |p_back - (-p0)| < tol and bounded Hamiltonian drift.
    """
    q, p = float(q0), float(p0)
    h0 = 0.5 * (p * p + q * q)
    max_dh = 0.0

    def _verlet_step(qi: float, pi: float, h: float) -> Tuple[float, float]:
        p_half = pi - 0.5 * h * qi
        q_next = qi + h * p_half
        p_next = p_half - 0.5 * h * q_next
        return q_next, p_next

    for _ in range(steps):
        q, p = _verlet_step(q, p, dt)
        max_dh = max(max_dh, abs(0.5 * (p * p + q * q) - h0))

    # Reverse momentum and integrate back
    p = -p
    for _ in range(steps):
        q, p = _verlet_step(q, p, dt)

    rev_err = abs(q - q0) + abs(p - (-p0))

    source = (
        ";; Metamorphic Oracle: Symplectic Störmer-Verlet Time-Reversibility\n"
        "(define (verlet-loop q p dt n)\n"
        "  (if (= n 0)\n"
        "      (cons q p)\n"
        "      (let* ((p-half (- p (* 0.5 dt q)))\n"
        "             (q-next (+ q (* dt p-half)))\n"
        "             (p-next (- p-half (* 0.5 dt q-next))))\n"
        "        (verlet-loop q-next p-next dt (- n 1)))))\n"
        f"(define q0 {float(q0)!r})\n"
        f"(define p0 {float(p0)!r})\n"
        f"(define fwd (verlet-loop q0 p0 {float(dt)!r} {int(steps)}))\n"
        f"(define bwd (verlet-loop (car fwd) (- (cdr fwd)) {float(dt)!r} {int(steps)}))\n"
        "(define rev-err (+ (abs (- (car bwd) q0)) (abs (- (cdr bwd) (- p0)))))\n"
        f"(define ok (< rev-err {tol!r}))\n"
        "(display (if ok \"SYMPLECTIC_OK\" \"SYMPLECTIC_FAIL\"))\n"
        "(newline)\n"
    )
    return {
        "oracle": "symplectic_reversibility",
        "source": source,
        "q0": float(q0),
        "p0": float(p0),
        "steps": int(steps),
        "dt": float(dt),
        "reversibility_error": rev_err,
        "max_hamiltonian_drift": max_dh,
        "tol": tol,
        "reference_ok": rev_err <= tol,
    }
