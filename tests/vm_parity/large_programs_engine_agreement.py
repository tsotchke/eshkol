"""Programs too large to keep as fixtures, generated and checked on every
engine: a maximum-width call, an over-width diagnostic, a 300000-element
list assembled from bounded calls, procedures declared with up to
ESHKOL_MAX_PARAMETERS parameters, and continuations re-entered after 1, 10
and 1000 later top-level definitions.

Usage: large_programs_engine_agreement.py <eshkol-run> <vm> <work-root> <case>
"""
from pathlib import Path
import re
import subprocess
import sys

runner, vm, work_root, case = sys.argv[1:5]
# With a VM whose operand stack is small (the 4096-slot build), only the VM
# source path runs: the point is that the depth a form needs does not grow
# with its length.
small_stack = len(sys.argv) > 5 and sys.argv[5] == "small-stack"
work = Path(work_root) / ("large_programs_" + case)
work.mkdir(parents=True, exist_ok=True)

HEADER = Path(__file__).resolve().parents[2] / "inc" / "eshkol" / "eshkol.h"
MAX_PARAMETERS = int(re.search(r"#define ESHKOL_MAX_PARAMETERS\s+(\d+)",
                               HEADER.read_text()).group(1))

MAX_CALL_ARGUMENTS = int(re.search(r"#define ESHKOL_MAX_CALL_ARGUMENTS\s+(\d+)",
                                   HEADER.read_text()).group(1))

def long_list_program(n, small, vm_only, source_only=False):
    body = [
        ";; A long literal operand list costs a constant number of operand-stack",
        ";; slots: the elements are consed through one accumulator in evaluation",
        ";; order, so the list's length does not bound the VM's stack size.",
    ]
    if vm_only:
        body.append(";; VM-ONLY: exercise the standalone operand stack")
    else:
        body.append(";; STDLIB: yes")
    if source_only:
        body.append(";; VM-SOURCE-ONLY: more instructions than one bytecode image carries")
    # The bound concerns one written call, not the number of elements a
    # list can hold. Keep testing a value larger than the default VM stack.
    chunks = ["(list %s)" % " ".join(str(i % 7) for i in range(start, min(n, start + MAX_CALL_ARGUMENTS)))
              for start in range(0, n, MAX_CALL_ARGUMENTS)]
    expr = chunks[0] if len(chunks) == 1 else "(append %s)" % " ".join(chunks)
    body += [";; OUTPUT: %d" % n, ";; OUTPUT: (0 1 6)", ";; OUTPUT: %d" % small,
             "(define long-list %s)" % expr,
             "(display (length long-list)) (newline)",
             "(display (list (car long-list) (cadr long-list) (list-ref long-list 6))) (newline)",
             "(display (apply + (list %s))) (newline)" % " ".join(["1"] * small)]
    return body


if case == "long_operand_list":
    # A single maximum-width call also runs on the 4096-slot VM.
    body = long_list_program(MAX_CALL_ARGUMENTS, 2000, vm_only=small_stack,
                             source_only=small_stack)
elif case == "long_operand_list_beyond_stack":
    body = long_list_program(300000, 2000, vm_only=True, source_only=True)
elif case == "call_over_limit":
    n = MAX_CALL_ARGUMENTS + 1
    body = [";; EXPECT-COMPILE: fail",
            ";; EXPECT-ERROR: A call takes at most %d arguments; this one passes %d" % (MAX_CALL_ARGUMENTS, n),
            "(display (list %s))" % " ".join(["1"] * n)]
elif case == "wide_arity":
    widths = [256, 1024, MAX_PARAMETERS]
    rest_fixed = 300
    body = [
        ";; A procedure may declare up to ESHKOL_MAX_PARAMETERS parameters on",
        ";; every engine; each is called here by name.",
        ";; STDLIB: yes",
    ]
    body += [";; OUTPUT: (0 %d %d)" % (k // 2, k - 1) for k in widths]
    body.append(";; OUTPUT: (%d (%d %d))" % (rest_fixed - 1, rest_fixed, rest_fixed + 1))
    for k in widths:
        names = " ".join("p%d" % i for i in range(k))
        args = " ".join(str(i) for i in range(k))
        body.append("(define (ends-%d %s) (list p0 p%d p%d))" % (k, names, k // 2, k - 1))
        body.append("(display (ends-%d %s)) (newline)" % (k, args))
    names = " ".join("a%d" % i for i in range(rest_fixed))
    args = " ".join(str(i) for i in range(rest_fixed + 2))
    body.append("(define (with-rest %s . more) (list a%d more))" % (names, rest_fixed - 1))
    body.append("(display (with-rest %s)) (newline)" % args)
elif case == "continuation_reentry_later_defines":
    # A continuation captured at top level, and one captured inside a
    # procedure, each re-entered twice after N later top-level definitions.
    # Every definition is executed again on re-entry and assigns its binding.
    counts = [1, 10, 1000]
    body = [
        ";; A continuation is re-entered after any number of later top-level",
        ";; definitions; each definition below the capture runs again and",
        ";; assigns the same location.",
        ";; STDLIB: yes",
    ]
    for n in counts:
        body += [";; OUTPUT: (top %d %d %d %d %d)" % (n, p, v, v, v + n - 1)
                 for p, v in ((1, 0), (2, 10), (3, 20))]
        body += [";; OUTPUT: (procedure %d %d %d %d)" % (n, p, v, v + n - 1)
                 for p, v in ((1, 42), (2, 43), (3, 44))]
    for n in counts:
        body += ["(define k-%d #f)" % n,
                 "(define passes-%d 0)" % n,
                 "(define v-%d (call/cc (lambda (c) (set! k-%d c) 0)))" % (n, n),
                 "(set! passes-%d (+ passes-%d 1))" % (n, n)]
        body += ["(define d-%d-%d (+ v-%d %d))" % (n, i, n, i) for i in range(n)]
        body += ["(display (list 'top %d passes-%d v-%d d-%d-0 d-%d-%d)) (newline)"
                 % (n, n, n, n, n, n - 1),
                 "(if (< passes-%d 3) (k-%d (* 10 passes-%d)))" % (n, n, n),
                 "(define pk-%d #f)" % n,
                 "(define ppasses-%d 0)" % n,
                 "(define (capture-%d x)" % n,
                 "  (let ((y (* x 2)))",
                 "    (+ y (call/cc (lambda (c) (set! pk-%d c) 0)))))" % n,
                 "(define pv-%d (capture-%d 21))" % (n, n),
                 "(set! ppasses-%d (+ ppasses-%d 1))" % (n, n)]
        body += ["(define e-%d-%d (+ pv-%d %d))" % (n, i, n, i) for i in range(n)]
        body += ["(display (list 'procedure %d ppasses-%d pv-%d e-%d-%d)) (newline)"
                 % (n, n, n, n, n - 1),
                 "(if (< ppasses-%d 3) (pk-%d ppasses-%d))" % (n, n, n)]
else:
    print("FAIL: unknown case %s" % case)
    sys.exit(2)

program = work / (case + ".esk")
program.write_text("\n".join(body) + "\n")

if small_stack:
    # A 4096-slot VM cannot carry the standard library's own frames here.
    body = [l for l in body if l != ";; STDLIB: yes"]
check = Path(__file__).with_name("check_program.py")
if subprocess.run([sys.executable, str(check), runner, vm, str(program), str(work)]).returncode:
    print("FAIL: %s disagrees across engines" % case)
    sys.exit(1)
print("PASS: %s agrees on JIT, AOT, VM source and VM ESKB" % case)
