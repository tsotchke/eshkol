"""`read` returns a long token as one datum, and refuses one over the input cap.

Usage: read_long_tokens.py <eshkol-run> <vm> <tokens|cap> <jit|aot|vm>

tokens: every token class -- integer, negative integer, rational, decimal,
        #x integer, identifier, |...| identifier, string and character -- at
        255, 256, 1000 and 100000 characters is read by the runtime `read`
        procedure as exactly one datum of the right class, with the right
        value or length.
cap:    under ESHKOL_MAX_SOURCE_BYTES=65536 a token longer than the cap raises
        a condition that guard catches, naming the cap, and the next `read`
        resumes after the refused token.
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
(define (class-of v)
  (cond ((char? v) "char") ((string? v) "string") ((symbol? v) "symbol")
        ((exact-integer? v) "integer")
        ((and (exact? v) (rational? v)) "rational")
        ((real? v) "real") (else "other")))
(define (detail-of v)
  (cond ((char? v) (number->string (char->integer v)))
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


def run(work, data, env):
    source = work / "read_tokens.esk"
    source.write_text(PROGRAM)
    data_path = work / "tokens.datum"
    data_path.write_text(data)
    env = dict(env, INPUT=str(data_path))
    if engine == "jit":
        command = [native, "-r", str(source)]
    elif engine == "vm":
        command = [vm, str(source)]
    else:
        executable = work / "read_tokens"
        subprocess.run([native, str(source), "-o", str(executable)], cwd=root,
                       env=env, timeout=600, check=True)
        command = [str(executable)]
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
    if mode == "tokens":
        cases = [case for n in (255, 256, 1000, 100000) for case in token_cases(n)]
        data = "\n".join(token for token, _ in cases) + "\n"
        expected = [line for _, line in cases] + [f"data {len(cases)}"]
    elif mode == "cap":
        cap = 65536
        env["ESHKOL_MAX_SOURCE_BYTES"] = str(cap)
        over = cap + 4464  # 70000 bytes
        refusal = (f"caught: read: token is {over} bytes, over the {cap}-byte input cap "
                   "(raise it with ESHKOL_MAX_SOURCE_BYTES or --max-source-bytes=N; "
                   "0 removes the cap)")
        data = "\n".join([
            "small", "7",
            DIGITS[:over], "after-integer",
            "s" + "a" * (over - 1), "after-identifier",
            "|" + "b" * over + "|", "after-bars",
            '"' + "c" * over + '"', "after-string",
            "#\\x" + "0" * (over - 3) + "41", "after-character",
            DIGITS[:cap], "|" + "d" * cap + "|",
        ]) + "\n"
        expected = ["symbol 5", "integer 1",
                    refusal, "symbol 13",
                    refusal, "symbol 16",
                    refusal, "symbol 10",
                    refusal, "symbol 12",
                    refusal, "symbol 15",
                    f"integer {cap}", f"symbol {cap}",
                    "data 9"]
    else:
        raise SystemExit(f"unknown mode {mode}")

    received = run(work, data, env)
    if received != expected:
        for index, (want, got) in enumerate(zip(expected, received)):
            if want != got:
                raise SystemExit(f"{engine} {mode}: line {index + 1}: expected "
                                 f"{want[:200]!r}, received {got[:200]!r}")
        raise SystemExit(f"{engine} {mode}: expected {len(expected)} lines, "
                         f"received {len(received)}: {received[-5:]!r}")
    print(f"PASS: {engine} {mode}: {len(expected) - 1} data checked")
