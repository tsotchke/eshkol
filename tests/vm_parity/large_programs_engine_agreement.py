"""Programs too large to keep as fixtures, generated and checked on every
engine: a 300000-element literal operand list (its operand-stack cost is
constant in the length) and procedures declared with up to
ESHKOL_MAX_PARAMETERS parameters.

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

def long_list_program(n, small, vm_only, source_only=False):
    body = [
        ";; A long literal operand list costs a constant number of operand-stack",
        ";; slots: the elements are consed through one accumulator in evaluation",
        ";; order, so the list's length does not bound the VM's stack size.",
    ]
    if vm_only:
        body.append(";; VM-ONLY: more datums in one form than the native node budget carries")
    else:
        body.append(";; STDLIB: yes")
    if source_only:
        body.append(";; VM-SOURCE-ONLY: more instructions than one bytecode image carries")
    body += [";; OUTPUT: %d" % n, ";; OUTPUT: (0 1 6)", ";; OUTPUT: %d" % small,
             "(define long-list (list %s))" % " ".join(str(i % 7) for i in range(n)),
             "(display (length long-list)) (newline)",
             "(display (list (car long-list) (cadr long-list) (list-ref long-list 6))) (newline)",
             "(display (apply + (list %s))) (newline)" % " ".join(["1"] * small)]
    return body


if case == "long_operand_list":
    # Within the native macro-expansion node budget, so every engine runs it.
    body = long_list_program(100000, 2000, vm_only=small_stack,
                             source_only=small_stack)
elif case == "long_operand_list_beyond_stack":
    # More elements than the VM's operand stack has slots
    # (ESHKOL_VM_STACK_SIZE defaults to 262144): the form still runs, which
    # it could not if each element held a slot of its own. The size stays
    # inside ESHKOL_VM_MAX_CODE so the bytecode path carries it too.
    body = long_list_program(300000, 2000, vm_only=True, source_only=True)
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
