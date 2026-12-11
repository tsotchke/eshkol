#!/usr/bin/env python3
"""gen_vm_diff_sweep.py: typed generator for the JIT/AOT/VM differential sweep.

Every generated program is closed, terminating and deterministic: it defines a
few global integers and helper functions, then prints a fixed number of result
lines, one `(display EXPR) (newline)` per line. Each EXPR is an exact integer
expression built from a typed grammar that concentrates on the places where the
three execution engines have separate implementations:

  * lambda and closure captures at varying depths, capture chains;
  * named let (summing loops, loops whose value is a lambda that escapes,
    lambdas created inside loops), letrec, internal define;
  * set! of captured and outer variables, closure counters;
  * do loops, call/cc escapes, dynamic-wind (normal and escaping exits);
  * apply / map / for-each / fold-left / sort / filter with closures;
  * with-region (results that escape, outer mutation from inside the region);
  * vectors, strings, characters, hash tables, association lists;
  * deep tail calls, varargs, exact rationals, inexact rounding;
  * string ports: write to a string, read it back;
  * derivative / gradient applied to closures over outer variables.

Side effects are only ever applied to variables created by the same form, and
all sequencing goes through `let*`/`begin`, so no result depends on the
unspecified order of argument evaluation. Every loop is a bounded counter.

The program text is a pure function of (seed, index); `generate(seed, index)`
returns (text, lines) where `lines` is the list of result expressions, used by
the shrinker in run_vm_diff_sweep.py.

Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import random

RESULT_LINES = 6


class Gen:
    def __init__(self, rng: random.Random, max_depth: int = 4):
        self.r = rng
        self.max_depth = max_depth
        self.n = 0
        self.fns = []  # (name, arity) callable int functions (pure)

    def fresh(self, base: str) -> str:
        self.n += 1
        return f"{base}{self.n}"

    def lit(self) -> str:
        return str(self.r.choice([0, 1, 2, 3, 5, 7, 10, 13, -1, -4, 42, 100, -17, 255]))

    def small(self) -> int:
        return self.r.randint(0, 5)

    def atom(self, env) -> str:
        if env and self.r.random() < 0.75:
            return self.r.choice(env)
        return self.lit()

    # ── integer expressions ─────────────────────────────────────────────
    def expr(self, env, depth: int) -> str:
        if depth <= 0:
            return self.atom(env)
        forms = FORMS
        name = self.r.choices([f[0] for f in forms], [f[1] for f in forms])[0]
        return getattr(self, "f_" + name)(env, depth - 1)

    def sub(self, env, depth):
        """A cheaper sub-expression (biased to shallow)."""
        return self.expr(env, self.r.randint(0, depth))

    def f_arith(self, env, d):
        a, b = self.sub(env, d), self.sub(env, d)
        op = self.r.choice(["+", "-", "mul", "max", "min", "quot", "mod"])
        if op == "mul":
            return f"(modulo (* {a} {b}) 9973)"
        if op == "quot":
            return f"(quotient {a} {self.r.choice([2, 3, 7, -5])})"
        if op == "mod":
            return f"(modulo {a} {self.r.choice([4, 9, 11, -6])})"
        return f"({op} {a} {b})"

    def cond(self, env, d):
        a, b = self.sub(env, d), self.sub(env, d)
        return self.r.choice([f"(< {a} {b})", f"(= {a} {b})", f"(even? {a})",
                              f"(and (> {a} 0) (< {b} 50))", f"(or (zero? {a}) (negative? {b}))",
                              f"(not (> {a} {b}))"])

    def f_if(self, env, d):
        c = self.cond(env, d)
        kind = self.r.randint(0, 3)
        if kind == 0:
            return f"(cond ({c} {self.sub(env, d)}) ((odd? {self.atom(env)}) {self.sub(env, d)}) (else {self.sub(env, d)}))"
        if kind == 1:
            return f"(case (modulo {self.atom(env)} 4) ((0 1) {self.sub(env, d)}) ((2) {self.sub(env, d)}) (else {self.sub(env, d)}))"
        return f"(if {c} {self.sub(env, d)} {self.sub(env, d)})"

    def f_let(self, env, d):
        n = self.r.randint(1, 3)
        names = [self.fresh("v") for _ in range(n)]
        star = self.r.random() < 0.5
        binds = []
        scope = list(env)
        for nm in names:
            binds.append(f"({nm} {self.sub(scope if star else env, d)})")
            if star:
                scope.append(nm)
        body = self.expr(env + names, d)
        return f"({'let*' if star else 'let'} ({' '.join(binds)}) {body})"

    def f_lambda_app(self, env, d):
        x, y = self.fresh("x"), self.fresh("y")
        if self.r.random() < 0.5:
            return f"((lambda ({x}) {self.expr(env + [x], d)}) {self.sub(env, d)})"
        return f"((lambda ({x} {y}) {self.expr(env + [x, y], d)}) {self.sub(env, d)} {self.sub(env, d)})"

    def f_capture_chain(self, env, d):
        xs = [self.fresh("c") for _ in range(self.r.randint(2, 4))]
        body = self.expr(env + xs, d)
        inner = body
        for x in reversed(xs):
            inner = f"(lambda ({x}) {inner})"
        call = inner
        for _ in xs:
            call = f"({call} {self.sub(env, max(0, d - 1))})"
        return call

    def f_call_fn(self, env, d):
        if not self.fns:
            return self.f_arith(env, d)
        name, arity = self.r.choice(self.fns)
        args = " ".join(self.sub(env, d) for _ in range(arity))
        return f"({name} {args})"

    def f_letrec(self, env, d):
        h, n, acc = self.fresh("h"), self.fresh("n"), self.fresh("acc")
        body = self.expr(env + [n, acc], d)
        if self.r.random() < 0.5:
            return (f"(letrec (({h} (lambda ({n} {acc}) (if (<= {n} 0) {acc} "
                    f"({h} (- {n} 1) (modulo (+ {acc} {body}) 10007)))))) ({h} {self.small()} {self.sub(env, d)}))")
        w = self.fresh("w")
        return (f"(let () (define ({h} {n}) {self.expr(env + [n], d)}) (define {w} {self.sub(env, d)}) "
                f"(+ ({h} {w}) ({h} {self.atom(env)})))")

    def f_named_let(self, env, d):
        loop, i, acc = self.fresh("loop"), self.fresh("i"), self.fresh("acc")
        k = self.small()
        body = self.expr(env + [i, acc], d)
        return (f"(let {loop} (({i} 0) ({acc} {self.sub(env, d)})) (if (>= {i} {k}) {acc} "
                f"({loop} (+ {i} 1) (modulo (+ {acc} {body}) 10007))))")

    def f_named_let_lambda(self, env, d):
        # A named let whose value is a lambda that escapes the loop.
        g, x, y = self.fresh("g"), self.fresh("x"), self.fresh("y")
        body = self.expr(env + [x, y], d)
        if self.r.random() < 0.5:
            return f"((let {g} (({x} {self.sub(env, d)})) (lambda ({y}) {body})) {self.sub(env, d)})"
        # loop runs a few iterations, then returns the lambda
        i = self.fresh("i")
        k = self.small()
        return (f"((let {g} (({i} 0) ({x} {self.sub(env, d)})) (if (< {i} {k}) ({g} (+ {i} 1) (+ {x} 1)) "
                f"(lambda ({y}) {body}))) {self.sub(env, d)})")

    def f_loop_closures(self, env, d):
        loop, i, fs, y, acc, f = (self.fresh("loop"), self.fresh("i"), self.fresh("fs"),
                                  self.fresh("y"), self.fresh("acc"), self.fresh("f"))
        k = self.r.randint(1, 5)
        body = self.expr(env + [i, y], d)
        arg = self.sub(env, d)
        if self.r.random() < 0.5:
            return (f"(let {loop} (({i} 0) ({fs} '())) (if (= {i} {k}) "
                    f"(fold-left (lambda ({acc} {f}) (modulo (+ ({f} {arg}) (* 3 {acc})) 10007)) 0 {fs}) "
                    f"({loop} (+ {i} 1) (cons (lambda ({y}) {body}) {fs}))))")
        v = self.fresh("vec")
        return (f"(let (({v} (make-vector {k} 0))) (do (({i} 0 (+ {i} 1))) ((= {i} {k})) "
                f"(vector-set! {v} {i} (lambda ({y}) {body}))) "
                f"(fold-left (lambda ({acc} {f}) (modulo (+ ({f} {arg}) (* 3 {acc})) 10007)) 0 (vector->list {v})))")

    def f_set_captured(self, env, d):
        c, bump, dd = self.fresh("cell"), self.fresh("bump"), self.fresh("d")
        kind = self.r.randint(0, 3)
        if kind == 0:
            return (f"(let (({c} {self.sub(env, d)})) (let (({bump} (lambda ({dd}) (set! {c} (+ {c} {dd})) {c}))) "
                    f"({bump} {self.sub(env, d)}) ({bump} {self.lit()}) {c}))")
        if kind == 1:
            i = self.fresh("i")
            return (f"(let (({c} 0)) (do (({i} 0 (+ {i} 1))) ((= {i} {self.small()})) "
                    f"((lambda () (set! {c} (modulo (+ {c} {self.expr(env + [i, c], d)}) 10007))))) {c})")
        if kind == 2:
            mk, s, nn, c1, c2 = (self.fresh("mk"), self.fresh("s"), self.fresh("cnt"),
                                 self.fresh("ca"), self.fresh("cb"))
            return (f"(let (({mk} (lambda ({s}) (let (({nn} {s})) (lambda () (set! {nn} (+ {nn} 1)) {nn}))))) "
                    f"(let (({c1} ({mk} {self.sub(env, d)})) ({c2} ({mk} {self.sub(env, d)}))) "
                    f"({c1}) ({c2}) ({c1}) (+ ({c1}) (* 100 ({c2})))))")
        # set! of a variable owned by an enclosing named-let iteration
        loop, i, acc = self.fresh("loop"), self.fresh("i"), self.fresh("acc")
        return (f"(let {loop} (({i} 0) ({acc} {self.sub(env, d)})) (if (>= {i} {self.small()}) {acc} "
                f"(begin (set! {acc} (modulo (+ {acc} {self.expr(env + [i, acc], d)}) 10007)) ({loop} (+ {i} 1) {acc}))))")

    def f_do(self, env, d):
        i, s = self.fresh("i"), self.fresh("s")
        return (f"(do (({i} 0 (+ {i} 1)) ({s} {self.sub(env, d)} (modulo (+ {s} {self.expr(env + [i, s], d)}) 10007))) "
                f"((>= {i} {self.small()}) {s}))")

    def f_callcc(self, env, d):
        k = self.fresh("k")
        kind = self.r.randint(0, 2)
        if kind == 0:
            return f"(call/cc (lambda ({k}) (+ {self.sub(env, d)} (if {self.cond(env, d)} ({k} {self.sub(env, d)}) {self.sub(env, d)}))))"
        if kind == 1:
            loop, i = self.fresh("loop"), self.fresh("i")
            return (f"(call/cc (lambda ({k}) (let {loop} (({i} 0)) (if (> {self.expr(env + [i], d)} {self.lit()}) ({k} {i}) "
                    f"(if (= {i} {self.small()}) -1 ({loop} (+ {i} 1)))))))")
        x = self.fresh("x")
        return (f"(+ 1 (call-with-current-continuation (lambda ({k}) (for-each (lambda ({x}) (if (> {x} {self.lit()}) ({k} {x}))) "
                f"(list {self.sub(env, d)} {self.sub(env, d)} {self.sub(env, d)})) 0)))")

    def f_dynwind(self, env, d):
        log, r, k = self.fresh("log"), self.fresh("r"), self.fresh("k")
        before = f"(lambda () (set! {log} (+ (* {log} 10) 1)))"
        after = f"(lambda () (set! {log} (+ (* {log} 10) 2)))"
        if self.r.random() < 0.5:
            thunk = f"(lambda () (set! {log} (+ (* {log} 10) 3)) {self.sub(env, d)})"
            return f"(let* (({log} 0) ({r} (dynamic-wind {before} {thunk} {after}))) (+ {r} (* 1000 {log})))"
        thunk = f"(lambda () ({k} {self.sub(env, d)}) 99)"
        return (f"(let* (({log} 0) ({r} (call/cc (lambda ({k}) (dynamic-wind {before} {thunk} {after}))))) "
                f"(+ {r} (* 1000 {log})))")

    def lst(self, env, d, n=None):
        n = n if n is not None else self.r.randint(1, 4)
        return "(list " + " ".join(self.sub(env, d) for _ in range(n)) + ")"

    def f_hof(self, env, d):
        x, acc, s = self.fresh("x"), self.fresh("acc"), self.fresh("s")
        kind = self.r.randint(0, 6)
        if kind == 0:
            return f"(apply + (map (lambda ({x}) {self.expr(env + [x], d)}) {self.lst(env, d)}))"
        if kind == 1:
            return f"(fold-left (lambda ({acc} {x}) (modulo (+ {self.expr(env + [acc, x], d)} {acc}) 10007)) {self.sub(env, d)} {self.lst(env, d)})"
        if kind == 2:
            return f"(car (sort {self.lst(env, d, self.r.randint(1, 5))} {self.r.choice(['<', '>'])}))"
        if kind == 3:
            return f"(length (filter (lambda ({x}) (> {x} {self.expr(env + [x], d)})) {self.lst(env, d)}))"
        if kind == 4:
            return f"(let (({s} 0)) (for-each (lambda ({x}) (set! {s} (+ {s} {self.expr(env + [x], d)}))) {self.lst(env, d)}) {s})"
        if kind == 5:
            y = self.fresh("y")
            return f"(apply (lambda ({x} {y}) {self.expr(env + [x, y], d)}) {self.lst(env, d, 2)})"
        r = self.fresh("rest")
        return f"((lambda ({x} . {r}) (+ {x} (length {r}) (apply + {r}))) {self.sub(env, d)} {self.sub(env, d)} {self.sub(env, d)})"

    def f_region(self, env, d):
        kind = self.r.randint(0, 3)
        rname = self.r.choice(["'scratch", "('sized 4096)"])
        if kind == 0:
            l = self.fresh("l")
            return f"(with-region {rname} (let (({l} {self.lst(env, d)})) (apply + {l})))"
        if kind == 1:
            x = self.fresh("x")
            return f"(apply + (with-region {rname} (map (lambda ({x}) {self.expr(env + [x], d)}) {self.lst(env, d)})))"
        if kind == 2:
            c = self.fresh("cell")
            return f"(let (({c} {self.sub(env, d)})) (with-region {rname} (set! {c} (+ {c} {self.sub(env, d)}))) {c})"
        z, y = self.fresh("z"), self.fresh("y")
        return f"((with-region {rname} (let (({z} {self.sub(env, d)})) (lambda ({y}) {self.expr(env + [z, y], d)}))) {self.sub(env, d)})"

    def f_vector(self, env, d):
        v, i = self.fresh("vec"), self.fresh("i")
        k = self.r.randint(1, 5)
        if self.r.random() < 0.5:
            return (f"(let (({v} (make-vector {k} 0))) (do (({i} 0 (+ {i} 1))) ((= {i} {k})) "
                    f"(vector-set! {v} {i} {self.expr(env + [i], d)})) (vector-ref {v} (modulo {self.atom(env)} {k})))")
        return f"(apply + (vector->list (list->vector {self.lst(env, d)})))"

    def f_string(self, env, d):
        a, b = self.sub(env, d), self.sub(env, d)
        kind = self.r.randint(0, 4)
        if kind == 0:
            return f'(string-length (string-append (number->string {a}) "ab" (number->string {b})))'
        if kind == 1:
            return f"(string->number (number->string {a}))"
        if kind == 2:
            return f"(char->integer (string-ref (number->string (abs {a})) 0))"
        if kind == 3:
            return f"(string->number (list->string (reverse (string->list (number->string (abs {a}))))))"
        return f'(if (string=? (number->string {a}) (number->string {b})) 1 (if (string<? (number->string {a}) (number->string {b})) 2 3))'

    def f_hash(self, env, d):
        h = self.fresh("ht")
        a, b, c = self.sub(env, d), self.sub(env, d), self.sub(env, d)
        if self.r.random() < 0.5:
            return (f"(let (({h} (make-hash-table))) (hash-table-set! {h} 1 {a}) (hash-table-set! {h} 2 {b}) "
                    f"(hash-table-set! {h} 1 {c}) (+ (hash-table-ref/default {h} 1 0) (hash-table-ref/default {h} 3 7) "
                    f"(length (hash-table-keys {h}))))")
        return (f'(let (({h} (make-hash-table))) (hash-table-set! {h} "k" {a}) (hash-table-set! {h} (number->string {b}) 5) '
                f'(+ (hash-table-ref/default {h} "k" 0) (hash-table-ref/default {h} (number->string {b}) 0)))')

    def f_assoc(self, env, d):
        a, b = self.sub(env, d), self.sub(env, d)
        return f"(cdr (assoc {b} (list (cons {a} 1) (cons {b} 2) (cons 0 3))))"

    def f_tail(self, env, d):
        loop, i, acc = self.fresh("loop"), self.fresh("i"), self.fresh("acc")
        n = self.r.choice([1000, 50000, 200000]) if d >= 2 else 1000
        a = self.atom(env)
        if self.r.random() < 0.6:
            return f"(let {loop} (({i} 0) ({acc} 0)) (if (= {i} {n}) {acc} ({loop} (+ {i} 1) (modulo (+ {acc} {i} {a}) 9973))))"
        ev, od, m = self.fresh("ev"), self.fresh("od"), self.fresh("m")
        return (f"(letrec (({ev} (lambda ({m}) (if (= {m} 0) 1 ({od} (- {m} 1))))) "
                f"({od} (lambda ({m}) (if (= {m} 0) 0 ({ev} (- {m} 1)))))) (+ ({ev} {n + (n % 3)}) {a}))")

    def f_numeric(self, env, d):
        a = self.sub(env, d)
        kind = self.r.randint(0, 4)
        if kind == 0:
            return f"(exact (round (* 1.5 {a})))"
        if kind == 1:
            return f"(exact (floor (/ (exact->inexact {a}) 4.0)))"
        if kind == 2:
            return f"(+ (numerator (/ {a} 6)) (* 100 (denominator (/ {a} 6))))"
        if kind == 3:
            return f"(* 6 (+ (/ {a} 6) (/ 1 3)))"
        return f"(exact (truncate (sqrt (abs {a}))))"

    def f_port(self, env, d):
        a, b = self.sub(env, d), self.sub(env, d)
        o = self.fresh("o")
        kind = self.r.randint(0, 2)
        if kind == 0:
            return f'(apply + (read (open-input-string (string-append "(" (number->string {a}) " " (number->string {b}) ")"))))'
        if kind == 1:
            return f"(let (({o} (open-output-string))) (write (list {a} {b}) {o}) (string-length (get-output-string {o})))"
        l = self.fresh("l")
        return (f"(let (({l} (read (open-input-string (let (({o} (open-output-string))) "
                f"(write (list {a} {b} (list {a})) {o}) (get-output-string {o})))))) "
                f"(- (car {l}) (cadr {l}) (car (caddr {l}))))")

    def f_ad(self, env, d):
        x, v = self.fresh("x"), self.fresh("v")
        a = self.sub(env, d)
        ca = f"(exact->inexact (modulo {a} 50))"
        if self.r.random() < 0.5:
            return f"(exact (round (* 100 (derivative (lambda ({x}) (* {x} {x} {ca})) 3.0))))"
        return (f"(exact (round (* 100 (vector-ref (gradient (lambda ({v}) (* (vector-ref {v} 0) (vector-ref {v} 1) {ca})) "
                f"(vector 2.0 3.0)) {self.r.randint(0, 1)}))))")


# (form, weight)
FORMS = [
    ("arith", 10), ("if", 5), ("let", 6), ("lambda_app", 5), ("capture_chain", 4), ("call_fn", 4),
    ("letrec", 4), ("named_let", 5), ("named_let_lambda", 3), ("loop_closures", 4), ("set_captured", 5),
    ("do", 3), ("callcc", 3), ("dynwind", 3), ("hof", 6), ("region", 3), ("vector", 3), ("string", 3),
    ("hash", 2), ("assoc", 1), ("tail", 1), ("numeric", 3), ("port", 2), ("ad", 2),
]


def generate(seed: int, index: int, lines: int = RESULT_LINES, max_depth: int = 4):
    rng = random.Random(seed * 1_000_003 + index)
    g = Gen(rng, max_depth)
    prelude = []
    globals_ = []
    for _ in range(rng.randint(1, 3)):
        nm = g.fresh("glob")
        prelude.append(f"(define {nm} {g.lit()})")
        globals_.append(nm)
    for _ in range(rng.randint(1, 3)):
        nm = g.fresh("fn")
        arity = rng.randint(1, 2)
        params = [g.fresh("p") for _ in range(arity)]
        body = g.expr(globals_ + params, rng.randint(1, 3))
        prelude.append(f"(define ({nm} {' '.join(params)}) {body})")
        g.fns.append((nm, arity))
    out = []
    items = []  # ("stmt", text) | ("line", text)
    for li in range(lines):
        if globals_ and rng.random() < 0.25:
            gv = rng.choice(globals_)
            items.append(("stmt", f"(set! {gv} (modulo (+ {gv} {g.expr(globals_, 1)}) 10007))"))
        items.append(("line", g.expr(globals_, rng.randint(1, max_depth))))
    return prelude, items


def render(prelude, items) -> str:
    out = list(prelude)
    for kind, text in items:
        out.append(text if kind == "stmt" else f"(display {text}) (newline)")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--count", type=int, default=3)
    a = ap.parse_args()
    for i in range(a.count):
        print(f";; ---- seed {a.seed} index {i}")
        print(render(*generate(a.seed, i)))


if __name__ == "__main__":
    main()
