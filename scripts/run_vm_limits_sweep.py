#!/usr/bin/env python3
"""run_vm_limits_sweep.py: below / at / above probes for engine capacity limits.

Each probe is a family of programs parameterised by a size N chosen around a
capacity that is fixed somewhere in the reader, the VM compiler, the VM
runtime or the native runtime (operand packing widths, table capacities,
frame and stack ceilings, region nesting, packed literal sizes, instruction
budget). Every program prints a value the harness computes independently, so
each engine outcome is one of

  correct      exit 0 and the expected output
  clean-error  non-zero exit (or a VM error report) with a diagnostic
  WRONG        exit 0 and a different output          -> finding
  CRASH        killed by a signal                        -> finding
  SILENT       exit 0 with no output and no diagnostic   -> finding
  timeout      exceeded the per-run limit
  memory-cap   passed the --max-rss-mb ceiling and was killed  -> finding

Every probe runs under a memory ceiling (--max-rss-mb, 4096 MiB by default):
it sets ESHKOL_MAX_HEAP, applies RLIMIT_AS where the OS enforces it, and a
watchdog kills a program whose resident set passes it. A probe that needs
more than the ceiling is a finding to report, not a reason to raise it --
these are capacity probes, and an uncapped run of this harness exhausted a
machine's memory and rebooted it on 2026-12-11.

A probe size where one engine is correct and another raises a clean error is
reported as a limit divergence (lower severity, but still a difference
between engines).

Usage:
  run_vm_limits_sweep.py --build-dir build --workdir DIR [--only NAME] [--quick]
                         [--max-rss-mb 4096] [--self-test-memory-cap]
Copyright (C) Tsotchke Corporation. MIT License.
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_vm_diff_sweep as ds  # noqa: E402


def disp(expr):
    return f"(display {expr}) (newline)\n"


def p_expr_nesting(n):
    return disp("(+ 1 " * n + "0" + ")" * n), str(n)


def p_quoted_nesting(n):
    return disp("(length (quote " + "(" * n + ")" * n + "))"), "1" if n > 0 else "0"


def p_read_nesting(n):
    s = "(" * n + ")" * n
    return disp(f'(let loop ((x (read (open-input-string "{s}"))) (d 0)) (if (null? x) d (loop (car x) (+ d 1))))'), str(n - 1)


def p_let_locals(n):
    binds = " ".join(f"(v{i} {i})" for i in range(n))
    return disp(f"(let ({binds}) (+ v0 v{n - 1}))"), str(n - 1)


def p_let_star_locals(n):
    binds = " ".join(f"(v{i} {i})" for i in range(n))
    return disp(f"(let* ({binds}) (+ v0 v{n - 1}))"), str(n - 1)


def p_internal_defines(n):
    body = " ".join(f"(define d{i} {i})" for i in range(n))
    return disp(f"(let () {body} (+ d0 d{n - 1}))"), str(n - 1)


def p_nested_let(n):
    s = "".join(f"(let ((a{i} {i})) " for i in range(n)) + f"(+ a0 a{n - 1})" + ")" * n
    return disp(s), str(n - 1)


def p_lambda_params(n):
    ps = " ".join(f"p{i}" for i in range(n))
    args = " ".join(str(i) for i in range(n))
    return disp(f"((lambda ({ps}) (+ p0 p{n - 1})) {args})"), str(n - 1)


def p_define_params(n):
    ps = " ".join(f"p{i}" for i in range(n))
    args = " ".join(str(i) for i in range(n))
    return f"(define (f {ps}) (+ p0 p{n - 1}))\n" + disp(f"(f {args})"), str(n - 1)


def p_call_args_list(n):
    return disp("(length (list " + " ".join(str(i % 10) for i in range(n)) + "))"), str(n)


def p_call_args_plus(n):
    return disp("(+ " + " ".join("1" for _ in range(n)) + ")"), str(n)


def p_vararg_args(n):
    return disp("((lambda args (length args)) " + " ".join("1" for _ in range(n)) + ")"), str(n)


def p_apply_list(n):
    return disp(f"(apply + (make-list {n} 1))"), str(n)


def p_apply_vararg(n):
    return disp(f"(apply (lambda args (length args)) (make-list {n} 1))"), str(n)


def p_upvalues(n):
    binds = " ".join(f"(v{i} 1)" for i in range(n))
    refs = " ".join(f"v{i}" for i in range(n))
    return disp(f"(let ({binds}) ((lambda () (+ {refs}))))"), str(n)


def p_upvalue_chain(n):
    s = "(let ((x 7)) " + "((lambda () " * n + "x" + "))" * n + ")"
    return disp(s), "7"


def p_closure_depth(n):
    # n nested lambdas each capturing its parameter and the outermost one
    inner = "(+ a0 a%d)" % (n - 1)
    for i in reversed(range(n)):
        inner = f"(lambda (a{i}) {inner})"
    call = inner
    for i in range(n):
        call = f"({call} {i})"
    return disp(call), str(n - 1)


def p_distinct_consts(n):
    return disp("(length (list " + " ".join(f"{i}.5" for i in range(n)) + "))"), str(n)


def p_distinct_strings(n):
    return disp("(length (list " + " ".join(f'"s{i}"' for i in range(n)) + "))"), str(n)


def p_globals(n):
    return "".join(f"(define g{i} {i})\n" for i in range(n)) + disp(f"(+ g0 g{n - 1})"), str(n - 1)


def p_toplevel_forms(n):
    return "(define acc 0)\n" + "(set! acc (+ acc 1))\n" * n + disp("acc"), str(n)


def p_forward_fns(n):
    defs = "".join(f"(define (f{i} x) (f{i + 1} (+ x 1)))\n" for i in range(n)) + f"(define (f{n} x) x)\n"
    return defs + disp("(f0 0)"), str(n)


def p_redefined(n):
    defs = "".join(f"(define r{i} 1)\n" for i in range(n)) + "".join(f"(define r{i} 2)\n" for i in range(n))
    return defs + disp(f"(+ r0 r{n - 1})"), "4"


def p_letrec_fns(n):
    binds = " ".join(f"(h{i} (lambda (x) (if (= x 0) {i} (h{(i + 1) % n} (- x 1)))))" for i in range(n))
    return disp(f"(letrec ({binds}) (h0 {n - 1}))"), str(n - 1)


def p_long_jump(n):
    body = " ".join("(set! y (+ y 1))" for _ in range(n))
    return disp(f"(let ((y 0) (x 1)) (if (> x 0) (begin {body} y) -1))"), str(n)


def p_long_loop_body(n):
    body = " ".join("(set! y (+ y 1))" for _ in range(n))
    return disp(f"(let ((y 0)) (let loop ((i 0)) (if (< i 2) (begin {body} (loop (+ i 1))) y)))"), str(2 * n)


def p_recursion(n):
    return ("(define (f n) (if (= n 0) 0 (+ 1 (f (- n 1)))))\n" + disp(f"(f {n})")), str(n)


def p_recursion_guarded(n):
    return ("(define (f n) (if (= n 0) 0 (+ 1 (f (- n 1)))))\n" +
            disp(f"(guard (e (#t 'caught)) (f {n}))")), str(n)


def p_map_recursion(n):
    # non-tail recursive list builder
    return ("(define (build n) (if (= n 0) '() (cons n (build (- n 1)))))\n" +
            disp(f"(length (build {n}))")), str(n)


def p_tail_loop(n):
    return disp(f"(let loop ((i 0)) (if (= i {n}) i (loop (+ i 1))))"), str(n)


def p_make_string(n):
    return disp(f"(string-length (make-string {n} #\\a))"), str(n)


def p_string_literal(n):
    return disp(f'(string-length "{"a" * n}")'), str(n)


def p_symbol_literal(n):
    return disp(f"(string-length (symbol->string 'S{'a' * n}))"), str(n + 1)


def p_make_vector(n):
    return disp(f"(vector-length (make-vector {n} 0))"), str(n)


def p_vector_literal(n):
    return disp("(vector-length #(" + " ".join("1" for _ in range(n)) + "))"), str(n)


def p_live_conses(n):
    return disp(f"(length (let loop ((i 0) (acc '())) (if (= i {n}) acc (loop (+ i 1) (cons i acc)))))"), str(n)


def p_hash_entries(n):
    return disp(f"(let ((h (make-hash-table))) (do ((i 0 (+ i 1))) ((= i {n})) (hash-table-set! h i i)) (hash-table-size h))"), str(n)


def p_symbols_interned(n):
    return disp(f"(let loop ((i 0) (c 0)) (if (= i {n}) c (loop (+ i 1) (if (symbol? (string->symbol (number->string i))) (+ c 1) c))))"), str(n)


def p_region_nesting(n):
    return disp("(with-region 'r " * n + "(+ 1 2)" + ")" * n), "3"


def p_region_nesting_escape(n):
    return disp("(length " + "(with-region 'r " * n + "(list 1 2 3)" + ")" * n + ")"), "3"


def p_bignum(n):
    return disp(f"(string-length (number->string (expt 2 {n})))"), str(int(n * math.log10(2)) + 1)


def p_output_string(n):
    return disp(f"(let ((o (open-output-string))) (do ((i 0 (+ i 1))) ((= i {n})) (write-char #\\x o)) (string-length (get-output-string o)))"), str(n)


def p_callcc_deep(n):
    return ("(define (f n k) (if (= n 0) (k 42) (+ 1 (f (- n 1) k))))\n" +
            disp(f"(call/cc (lambda (k) (f {n} k)))")), "42"


def p_dynwind_nesting(n):
    s = "(dynamic-wind (lambda () #f) (lambda () " * n + "5" + ") (lambda () #f))" * n
    return disp(s), "5"


def p_identifier_length(n):
    name = "v" + "x" * n
    return disp(f"(let (({name} 9)) {name})"), "9"


def p_list_literal(n):
    return disp("(length '(" + " ".join("1" for _ in range(n)) + "))"), str(n)


PROBES = {
    # name: (fn, sizes)
    "expr_nesting": (p_expr_nesting, [100, 1000, 10000, 100000]),
    "quoted_nesting": (p_quoted_nesting, [100, 1000, 10000, 100000]),
    "read_nesting": (p_read_nesting, [100, 1000, 10000, 100000]),
    "let_locals": (p_let_locals, [255, 256, 257, 511, 512, 513, 32767, 32768, 70000]),
    "let_star_locals": (p_let_star_locals, [511, 512, 513, 70000]),
    "internal_defines": (p_internal_defines, [255, 256, 257, 512, 513, 5000]),
    "nested_let": (p_nested_let, [255, 256, 257, 512, 513, 5000]),
    "lambda_params": (p_lambda_params, [16, 17, 31, 32, 64, 255, 256, 257, 512, 513, 65535, 65536, 70000]),
    "define_params": (p_define_params, [255, 256, 257, 512, 513, 65536]),
    "call_args_list": (p_call_args_list, [255, 256, 257, 65535, 65536, 70000]),
    "call_args_plus": (p_call_args_plus, [255, 256, 257, 65535, 65536, 70000]),
    "vararg_args": (p_vararg_args, [255, 256, 257, 65535, 65536, 70000]),
    "apply_list": (p_apply_list, [1000, 65536, 262143, 262144, 300000, 1000000]),
    "apply_vararg": (p_apply_vararg, [1000, 65536, 262144, 300000]),
    "upvalues": (p_upvalues, [255, 256, 257, 512, 513, 2000]),
    "upvalue_chain": (p_upvalue_chain, [31, 32, 100, 255, 256, 257, 1000]),
    "closure_depth": (p_closure_depth, [31, 32, 64, 255, 256, 257, 1000]),
    "distinct_consts": (p_distinct_consts, [4095, 4096, 4097, 65536, 70000]),
    "distinct_strings": (p_distinct_strings, [4096, 4097, 65536, 70000]),
    "globals": (p_globals, [255, 256, 257, 4096, 70000]),
    "toplevel_forms": (p_toplevel_forms, [1000, 10000, 70000]),
    "forward_fns": (p_forward_fns, [255, 256, 257, 300]),
    "redefined": (p_redefined, [127, 128, 129, 300]),
    "letrec_fns": (p_letrec_fns, [255, 256, 257, 300]),
    "long_jump": (p_long_jump, [1000, 10000, 40000, 70000]),
    "long_loop_body": (p_long_loop_body, [1000, 10000, 40000, 70000]),
    "recursion": (p_recursion, [1000, 10000, 65535, 65536, 100000, 1000000]),
    "recursion_guarded": (p_recursion_guarded, [65536, 1000000, 10000000]),
    "map_recursion": (p_map_recursion, [10000, 65536, 100000, 1000000]),
    "tail_loop": (p_tail_loop, [1000000, 5000000, 20000000]),
    "make_string": (p_make_string, [1000000, 16777216, 100000000]),
    "string_literal": (p_string_literal, [65535, 65536, 1048576, 1048577, 2000000]),
    "symbol_literal": (p_symbol_literal, [255, 256, 65536, 1048577]),
    "make_vector": (p_make_vector, [1000000, 16777216, 100000000]),
    "vector_literal": (p_vector_literal, [255, 256, 65536, 70000]),
    "list_literal": (p_list_literal, [65536, 262144, 300000]),
    "live_conses": (p_live_conses, [1000000, 16777216, 20000000]),
    "hash_entries": (p_hash_entries, [100000, 1000000]),
    "symbols_interned": (p_symbols_interned, [100000, 1000000]),
    "region_nesting": (p_region_nesting, [63, 64, 65, 100]),
    "region_nesting_escape": (p_region_nesting_escape, [63, 64, 65, 100]),
    "bignum": (p_bignum, [1000, 100000, 1000000]),
    "output_string": (p_output_string, [1000000, 10000000]),
    "callcc_deep": (p_callcc_deep, [1000, 65536, 100000]),
    "dynwind_nesting": (p_dynwind_nesting, [32, 33, 100, 1000, 10000]),
    "identifier_length": (p_identifier_length, [255, 256, 4096, 65536]),
}

QUICK = {
    "lambda_params": [16, 17, 255, 256, 257], "upvalue_chain": [31, 32], "dynwind_nesting": [32, 33], "upvalues": [255, 256, 257], "let_locals": [511, 512, 513],
    "forward_fns": [255, 256, 257], "redefined": [127, 128, 129], "letrec_fns": [255, 256, 257],
    "region_nesting": [63, 64, 65], "distinct_consts": [4095, 4096, 4097], "long_jump": [40000],
}


def outcome(r: ds.Result, expected: str) -> str:
    if r.status == "memory-cap":
        return "memory-cap"
    if r.status == "timeout":
        return "timeout"
    if r.status == "signal":
        return "CRASH"
    if r.status == "error":
        return "clean-error" if (r.err.strip() or r.out.strip()) else "SILENT-ERROR"
    if r.out.strip() == expected:
        return "correct"
    if not r.out.strip():
        return "SILENT"
    return "WRONG"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--timeout", type=float, default=120)
    # Capacity probes are deliberately extreme, so they run few at a time:
    # rule 5 of the memory-safety addendum caps any generated-program harness
    # at 6 parallel jobs, and 6 of these at the default ceiling already allows
    # 24 GiB.
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--max-rss-mb", type=int, default=ds.DEFAULT_MAX_RSS_MB,
                    help="per-program memory ceiling: sets ESHKOL_MAX_HEAP and RLIMIT_AS, and "
                         "kills a program whose resident set passes it (outcome `memory-cap`)")
    ap.add_argument("--self-test-memory-cap", action="store_true",
                    help="check that a deliberately allocating program is killed under the cap, and exit")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    a.build_dir = os.path.abspath(a.build_dir)
    wd = os.path.abspath(a.workdir)
    os.makedirs(wd, exist_ok=True)
    ds.CFG.update(eshkol_run=os.path.join(a.build_dir, "eshkol-run"), vm=os.path.join(a.build_dir, "eshkol-vm-standalone-test"),
                  timeout=a.timeout, workdir=wd, max_rss_mb=a.max_rss_mb)
    if a.jobs > 6:
        print(f"--jobs {a.jobs} exceeds the 6-job ceiling for generated-program harnesses", file=sys.stderr)
        return 2
    if a.self_test_memory_cap:
        return ds.self_test_memory_cap(wd)
    table = QUICK if a.quick else {k: v[1] for k, v in PROBES.items()}
    if a.only:
        table = {k: v for k, v in table.items() if k in a.only.split(",")}
    tasks = [(name, n) for name, sizes in table.items() for n in sizes]

    from concurrent.futures import ProcessPoolExecutor
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs, initializer=ds.init_cfg, initargs=(dict(ds.CFG),)) as ex:
        futs = [ex.submit(run_probe, name, n, wd) for name, n in tasks]
        with open(os.path.join(wd, "limits-progress.jsonl"), "w") as prog:
            for f in futs:
                try:
                    row = f.result()
                except Exception as e:  # a harness defect must not lose the other rows
                    row = {"probe": "?", "n": -1, "expected": "", "outcomes": {"harness": f"EXC {e}"}}
                rows.append(row)
                prog.write(json.dumps(row) + "\n")
                prog.flush()
    findings = 0
    with open(os.path.join(wd, "limits.jsonl"), "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    for row in rows:
        oc = row["outcomes"]
        # memory-cap is a finding: the probe grew past a ceiling the engine
        # was supposed to refuse at, so nothing in the engine bounded it.
        bad = [k for k, v in oc.items() if v in ("WRONG", "CRASH", "SILENT", "SILENT-ERROR", "memory-cap")]
        div = len({v for v in oc.values() if v not in ("timeout", "memory-cap")}) > 1
        flag = "FINDING" if bad else ("diverge" if div else "")
        if bad:
            findings += 1
        print(f"{row['probe']:24s} N={row['n']:<10d} " + " ".join(f"{k}={v}" for k, v in oc.items()) + f"  {flag}")
    return 1 if (a.quick and findings) else 0


def run_probe(name, n, wd):
    fn = PROBES[name][0]
    text, expected = fn(n)
    slot = os.path.join(wd, "slots", f"pid{os.getpid()}")  # reused per worker process
    res = ds.run_engines(slot, text)
    oc = {k: outcome(r, expected) for k, r in res.items()}
    row = {"probe": name, "n": n, "expected": expected, "outcomes": oc,
           "detail": {k: {"status": r.status, "rc": r.rc, "out": r.out[:300], "err": r.err[-600:]} for k, r in res.items()}}
    if any(v != "correct" for v in oc.values()):
        os.makedirs(os.path.join(wd, "cases"), exist_ok=True)
        with open(os.path.join(wd, "cases", f"{name}-{n}.esk"), "w") as fh:
            fh.write(text)
    return row


if __name__ == "__main__":
    sys.exit(main())
