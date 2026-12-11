"""A source unit with thousands of top-level definitions and forms runs the
same on every engine, including the ESKB path (bytecode emission has no fixed
form or definition ceiling)."""
from pathlib import Path
import subprocess
import sys

runner, vm, work_root = sys.argv[1:]
work = Path(work_root) / "large_unit_engine_agreement"
work.mkdir(parents=True, exist_ok=True)

N_DEFINES = 4500   # more top-level definitions than the old 2048-form prescan held
N_FORMS = 10500    # more top-level forms than any former fixed table
lines = [";; OUTPUT: %d" % (sum(range(N_DEFINES))),
         ";; OUTPUT: %d" % (N_FORMS - N_DEFINES),
         ";; OUTPUT: 2"]
lines += ["(define g%d %d)" % (i, i) for i in range(N_DEFINES)]
lines.append("(define total 0)")
lines += ["(set! total (+ total g%d))" % i for i in range(N_DEFINES)]
lines.append("(display total) (newline)")
lines.append("(define count 0)")
lines += ["(set! count (+ count 1))" for _ in range(N_FORMS - 2 * N_DEFINES)]
lines.append("(display (+ count %d)) (newline)" % N_DEFINES)
# A name defined twice is assigned in place (R7RS 5.3.1), however late it
# appears in the unit.
lines.append("(define (late) 1) (define (use-late) (late)) (define (late) 2)")
lines.append("(display (use-late)) (newline)")
program = work / "large_unit.esk"
program.write_text("\n".join(lines) + "\n")

check = Path(__file__).with_name("check_program.py")
result = subprocess.run([sys.executable, str(check), runner, vm, str(program), str(work)])
if result.returncode != 0:
    print("FAIL: large source unit disagrees across engines")
    sys.exit(1)
print("PASS: large source unit agrees on JIT, AOT, VM source and VM ESKB")
