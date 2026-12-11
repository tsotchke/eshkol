"""`read` has no hidden length or depth limit; malformed input raises a catchable
condition, and the next `read` resumes after the refused top-level datum.

Usage: read_long_tokens.py <eshkol-run> <vm> <mode> <jit|aot|vm>

tokens: every token class -- integer, negative integer, rational, decimal,
        #x integer, identifier, |...| identifier, string and character -- at
        255, 256, 1000 and 100000 characters is read by the runtime `read`
        procedure as exactly one datum of the right class, with the right
        value or length.
cap:    under ESHKOL_MAX_SOURCE_BYTES=65536 a token longer than the cap raises
        a condition that guard catches, naming the cap, and the next `read`
        resumes after the refused top-level datum -- also when the token sits
        inside a list or vector.
malformed: an unterminated string, list or |...| identifier, a malformed
        escape, an unknown character name, a stray `)`, a misplaced dot and
        number syntax without a value each raise a catchable condition, and
        reading resumes after the datum.
depth:  lists, vectors and quotations nested 100000 deep read whole.
stream: on a pipe that stays open, a token over the cap is refused at once,
        without waiting for a delimiter that never comes.
nul:    a token is classified by its length and bytes: `#t`, `#true`, `#f`,
        `#false` and a number followed by a NUL byte and more bytes read as
        identifiers (not booleans or numbers), and a character name with a NUL byte in it names no
        character.
source: identifiers of 128 to 1000 bytes in program source -- defined,
        called, quoted, |...|, macro keywords, library exports, two sharing
        a 127-byte prefix -- and a string literal longer than 1 MiB compile
        and run alike on every engine.
"""
from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

native, vm, mode, engine = sys.argv[1:]
root = Path(__file__).resolve().parents[2]

PROGRAM = r"""
(define (depth-of v next)
  (let loop ((x v) (d 0)) (let ((y (next x))) (if y (loop y (+ d 1)) d))))
(define (class-of v)
  (cond ((pair? v) "list") ((vector? v) "vector")
        ((char? v) "char") ((string? v) "string") ((symbol? v) "symbol")
        ((exact-integer? v) "integer")
        ((and (exact? v) (rational? v)) "rational")
        ((real? v) "real") (else "other")))
(define (detail-of v)
  (cond ((pair? v)
         (number->string
          (depth-of v (lambda (x)
                        (cond ((and (pair? x) (eq? (car x) 'quote)) (cadr x))
                              ((pair? x) (car x))
                              (else #f))))))
        ((vector? v)
         (number->string
          (depth-of v (lambda (x) (and (vector? x) (> (vector-length x) 0) (vector-ref x 0))))))
        ((char? v) (number->string (char->integer v)))
        ((string? v) (number->string (string-length v)))
        ((symbol? v) (number->string (string-length (symbol->string v))))
        ((exact? v) (number->string (string-length (number->string v))))
        ((number? v) (number->string v))
        (else "")))
(define (try-read port)
  (guard (e (#t (cons 'caught (if (error-object? e) (error-object-message e) "other"))))
    (read port)))
(define port (open-input-file (get-environment-variable "INPUT")))
(define (loop count)
  (let ((v (try-read port)))
    (cond ((eof-object? v)
           (display "data ") (display count) (newline))
          ((and (pair? v) (eq? (car v) 'caught))
           (display "caught: ") (display (cdr v)) (newline) (loop count))
          (else
           (display (class-of v)) (display " ") (display (detail-of v)) (newline)
           (loop (+ count 1))))))
(loop 0)
"""

DIGITS = "123456789" * 20000


def number_line(value):
    if isinstance(value, Fraction) and value.denominator == 1:
        value = value.numerator
    if isinstance(value, int):
        return f"integer {len(str(value))}"
    return f"rational {len(f'{value.numerator}/{value.denominator}')}"


def token_cases(n):
    """(token text, expected output line) for each class at n characters."""
    cases = []
    integer = DIGITS[:n]
    cases.append((integer, number_line(int(integer))))
    negative = "-" + DIGITS[:n - 1]
    cases.append((negative, number_line(int(negative))))
    rational = "7" * (n - 2) + "/3"
    cases.append((rational, number_line(Fraction(int("7" * (n - 2)), 3))))
    decimal = "1." + "5" * (n - 2)
    cases.append((decimal, f"real {float(decimal)!r}"))
    hexadecimal = "#x" + "f" * (n - 2)
    cases.append((hexadecimal, number_line(int("f" * (n - 2), 16))))
    identifier = "s" + "a" * (n - 1)
    cases.append((identifier, f"symbol {n}"))
    bars = "|" + ("x y" * n)[:n] + "|"
    cases.append((bars, f"symbol {n}"))
    string = '"' + "s" * n + '"'
    cases.append((string, f"string {n}"))
    character = "#\\x" + "0" * (n - 5) + "41"   # n characters after the hash
    assert len(character) == n
    cases.append((character, "char 65"))
    return cases


STREAM_PROGRAM = r"""
(display (guard (e (#t (if (error-object? e) (error-object-message e) "other"))) (read)))
(newline)
"""


def compile_or_command(work, source, env):
    if engine == "jit":
        return [native, "-r", str(source)]
    if engine == "vm":
        return [vm, str(source)]
    executable = work / (source.stem + "-program")
    subprocess.run([native, str(source), "-o", str(executable)], cwd=root,
                   env=env, timeout=600, check=True)
    return [str(executable)]


def run_stream(work, env):
    """Feeds cap+1 digits through a pipe that stays open: the condition must
    come back without waiting for a delimiter."""
    source = work / "read_stream.esk"
    source.write_text(STREAM_PROGRAM)
    command = compile_or_command(work, source, env)
    child = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    child.stdin.write(DIGITS[:65537].encode())
    child.stdin.flush()
    # The pipe stays open: a reader that drains to a delimiter never ends.
    try:
        child.wait(timeout=300)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()
        raise SystemExit(f"{engine} stream: read waited for a delimiter")
    finally:
        try:
            child.stdin.close()
        except (BrokenPipeError, ValueError, OSError):
            pass
    return child.stdout.read().decode(errors="replace").splitlines()


def run(work, data, env):
    source = work / "read_tokens.esk"
    source.write_text(PROGRAM)
    data_path = work / "tokens.datum"
    data_path.write_text(data)
    env = dict(env, INPUT=str(data_path))
    command = compile_or_command(work, source, env)
    result = subprocess.run(command, cwd=root, env=env, capture_output=True,
                            timeout=900)
    if result.returncode != 0:
        raise SystemExit(f"{engine} {mode}: status {result.returncode}\n"
                         f"{result.stderr.decode(errors='replace')[-2000:]}")
    return result.stdout.decode(errors="replace").splitlines()


with tempfile.TemporaryDirectory(prefix=f"read-long-tokens-{mode}-",
                                 dir=Path.cwd()) as scratch:
    work = Path(scratch)
    env = dict(os.environ, ESHKOL_VM_NO_DISASM="1", ESHKOL_JIT_CACHE="0",
               ESHKOL_AOT_MODULE_CACHE_DIR=str(work / "modules"))
    prefix = False
    if mode == "tokens":
        cases = [case for n in (255, 256, 1000, 100000) for case in token_cases(n)]
        # Exact exponents far past 4096 digits, bounded only by the input cap.
        cases += [("#e1e5000", number_line(10 ** 5000)),
                  ("#e15e-5000", number_line(Fraction(15, 10 ** 5000))),
                  ("#e1e100000", number_line(10 ** 100000))]
        data = "\n".join(token for token, _ in cases) + "\n"
        expected = [line for _, line in cases] + [f"data {len(cases)}"]
    elif mode == "cap":
        cap = 65536
        env["ESHKOL_MAX_SOURCE_BYTES"] = str(cap)
        over = cap + 4464
        refusal = (f"caught: read: token is longer than the {cap}-byte input cap "
                   "(raise it with ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; "
                   "0 removes the cap)")
        data = "\n".join([
            "small", "7",
            DIGITS[:over], "after-integer",
            "s" + "a" * (over - 1), "after-identifier",
            "|" + "b" * over + "|", "after-bars",
            '"' + "c" * over + '"', "after-string",
            "#\\x" + "0" * (over - 3) + "41", "after-character",
            "(a " + DIGITS[:over] + " (b \"c)\" |d)|) #\\) e)", "after-list",
            "#(1 (2 " + "z" * over + ") 3)", "after-vector",
            "'(q \"" + "y" * over + "\" r)", "after-quote",
            DIGITS[:cap], "|" + "d" * cap + "|",
        ]) + "\n"
        expected = ["symbol 5", "integer 1",
                    refusal, "symbol 13",
                    refusal, "symbol 16",
                    refusal, "symbol 10",
                    refusal, "symbol 12",
                    refusal, "symbol 15",
                    refusal, "symbol 10",
                    refusal, "symbol 12",
                    refusal, "symbol 11",
                    f"integer {cap}", f"symbol {cap}",
                    "data 12"]
    elif mode == "malformed":
        data = "\n".join([
            "(1 1/0 2) a",
            "#\\foo b",
            '"x\\qy" c',
            "|p\\qr| d",
            ") e",
            "(1 . ) f",
            "(. 1) g",
            "(1 . 2 3) h",
            "#(1 #(2 |x\\qy| 3) 4) i",
            "#e1e99999999999 j",
            '"unterminated',
        ])
        expected = ["caught: read: 1/0: ", "symbol 1",
                    "caught: read: unknown character name #\\foo", "symbol 1",
                    "caught: read: malformed string escape", "symbol 1",
                    "caught: read: unknown escape \\q in |...| identifier", "symbol 1",
                    "caught: read: unexpected )", "symbol 1",
                    "caught: read: expected a datum after the dot", "symbol 1",
                    "caught: read: a dot in a list must follow at least one datum", "symbol 1",
                    "caught: read: expected ) after the datum following a dot", "symbol 1",
                    "caught: read: unknown escape \\q in |...| identifier", "symbol 1",
                    "caught: read: #e1e99999999999: exact number has more digits", "symbol 1",
                    "caught: read: unterminated string", "data 10"]
        prefix = True
    elif mode == "depth":
        n = 100000
        data = "\n".join([
            "(" * n + "x" + ")" * n,
            "#(" * n + "1" + ")" * n,
            "'" * n + "q",
            "(" * n,
        ])
        expected = [f"list {n}", f"vector {n}", f"list {n}",
                    "caught: read: end of input inside a list", "data 3"]
        prefix = True
    elif mode == "nul":
        data = "\n".join([
            "#t\0x", "#true\0", "#f\0", "#false\0y", "12\0", "#t",
            "#\\space\0", "#\\nul\0z", "#\\a\0",
        ]) + "\n"
        # The class is what is checked: a symbol's spelling may not hold a
        # NUL byte on every engine, but it must never read as #t, #f or 12.
        expected = ["symbol", "symbol", "symbol", "symbol", "symbol", "other ",
                    "caught: read: unknown character name",
                    "caught: read: unknown character name",
                    "caught: read: unknown character name", "data 6"]
        prefix = True
    elif mode == "source":
        a, b = "a" * 300, "b" * 1000
        p, f, m, q = "p" * 127, "f" * 200, "m" * 150, "q" * 200
        bars = ("c c" * 500)[:500]
        big = 1100000
        program = "\n".join([
            f"(define-library (longlib) (export {q}) (import (scheme base))",
            f"  (begin (define {q} 7)))",
            "(import (longlib))",
            f"(define {a} 41)",
            f"(display (+ {a} 1)) (newline)",
            f"(display (string-length (symbol->string '{b}))) (newline)",
            f"(display (string-length (symbol->string '|{bars}|))) (newline)",
            f"(define ({f} x) (* x 2))",
            f"(display ({f} 21)) (newline)",
            f"(define-syntax {m} (syntax-rules () ((_ x) (+ x 1))))",
            f"(display ({m} 1)) (newline)",
            f"(define {p}A 1) (define {p}B 2)",
            f"(display (list {p}A {p}B)) (newline)",
            f"(display (eq? '{b} (string->symbol (make-string 1000 #\\b)))) (newline)",
            f'(display (string-length "{"s" * big}")) (newline)',
            f"(display {q}) (newline)",
        ]) + "\n"
        source = work / "long_source.esk"
        source.write_text(program)
        result = subprocess.run(compile_or_command(work, source, env), cwd=root, env=env,
                                capture_output=True, timeout=900)
        received = result.stdout.decode(errors="replace").splitlines()
        expected = ["42", "1000", "500", "42", "2", "(1 2)", "#t", str(big), "7"]
        if result.returncode != 0 or received != expected:
            raise SystemExit(f"{engine} source: status {result.returncode}, expected {expected}, "
                             f"received {received}\n{result.stderr.decode(errors='replace')[-1500:]}")
        print(f"PASS: {engine} source: {len(expected)} values")
        sys.exit(0)
    elif mode == "stream":
        env["ESHKOL_MAX_SOURCE_BYTES"] = "65536"
        received = run_stream(work, env)
        want = ("read: token is longer than the 65536-byte input cap (raise it with "
                "ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; 0 removes the cap)")
        if received != [want]:
            raise SystemExit(f"{engine} stream: expected {want!r}, received {received!r}")
        print(f"PASS: {engine} stream: refused without a delimiter")
        sys.exit(0)
    else:
        raise SystemExit(f"unknown mode {mode}")

    received = run(work, data, env)
    if mode == "nul":
        received = [got.split(" ")[0] if got.startswith("symbol ") else got
                    for got in received]
    if prefix:
        received = [got[:len(want)] if want.startswith("caught:") else got
                    for want, got in zip(expected, received)] + received[len(expected):]
    if received != expected:
        for index, (want, got) in enumerate(zip(expected, received)):
            if want != got:
                raise SystemExit(f"{engine} {mode}: line {index + 1}: expected "
                                 f"{want[:200]!r}, received {got[:200]!r}")
        raise SystemExit(f"{engine} {mode}: expected {len(expected)} lines, "
                         f"received {len(received)}: {received[-5:]!r}")
    print(f"PASS: {engine} {mode}: {len(expected) - 1} data checked")
