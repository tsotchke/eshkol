"""Exercise the entry-only candidate with a built native eshkol-run and LLVM 21."""
import os
from collections import Counter
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


compiler = Path(sys.argv[1]).resolve()
flag = "--specialize-known-procs"
source = """
(define touches 0)
(define seen 0)
(define (touch x) (set! touches (+ touches 1)) x)
(define (plus-one x) (set! seen touches) (+ x 1))
(define (plus-ten x) (set! seen touches) (+ x 10))
(define (consume f x) (f (touch x)))
(define (known x) (+ 0 (consume plus-one x)))
(define (relay f x) (+ 0 (consume f x)))
(define (make-shift d) (lambda (x) (+ x d)))
(define (loop-op f n x)
  (if (= n 0) x (loop-op plus-ten (- n 1) (consume f x))))
(display (known 4)) (newline)
(display seen) (newline)
(let ((plus-one (make-shift 3))) (display (relay plus-one 4))) (newline)
(let ((f plus-ten)) (set! f plus-one) (display (relay f 4))) (newline)
(display (loop-op plus-one 3 0)) (newline)
(let ((a (make-shift 3)) (b (make-shift 9)))
 (display (relay a 10)) (newline) (display (relay b 10)) (newline))
(display (relay (if (= touches 8) plus-ten plus-one) 2)) (newline)
(display touches) (newline)
"""
expected = "5\n1\n7\n5\n21\n13\n19\n12\n9\n"


def run(args, cwd, success=True):
    p = subprocess.run(args, cwd=cwd, stdin=subprocess.DEVNULL, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=100)
    if success and p.returncode:
        raise RuntimeError(f"{args} returned {p.returncode}\n{p.stderr[-2500:]}")
    return p


def audit_guards(body):
    guards = list(re.finditer(
        r"  (%\w+) = icmp eq ptr (%\w+), @plus-one\n"
        r"  (%\w+) = icmp eq ptr (%\w+), null\n"
        r"  (%known\.callback\w*) = and i1 \1, \3\n"
        r"  br i1 \5, label %(\w+), label %(\w+)\n\n"
        r"\6:[^\n]*\n  (%\w+) = call %eshkol_tagged_value @plus-one\(([^\n()]*)\)\n"
        r"  br label %(\w+)\n\n"
        r"\7:[^\n]*\n  (%\w+) = call %eshkol_tagged_value @__eshkol_native_closure_call_1"
        r"\(ptr \2, ptr (%\w+), \9\)\n  br label %\10\n\n"
        r"\10:[^\n]*\n  %callback\.result\w* = phi %eshkol_tagged_value "
        r"\[ \8, %\6 \], \[ \11, %\7 \]", body))
    if not guards or len(guards) != body.count("br i1 %known.callback"):
        raise RuntimeError("an emitted guard failed the structural audit")
    for guard in guards:
        slots, env = guard[12], guard[4]
        if f"{slots} = getelementptr i8, ptr {env}, i64 8\n" not in body[:guard.start()]:
            raise RuntimeError("the null check did not use the fallback's raw environment")
    return len(guards)


def check_clone_limits(work):
    source = [f"(define (op{i} x) (+ x {i}))" for i in range(9)]
    source.extend(f"(define (apply{i} f x) (+ {i} (f x)))" for i in range(9))
    source.append("(define total 0)")
    for i in range(9):
        for j in range(9):
            source.append(f"(set! total (+ total (apply{i} op{j} 1)))")
    source.append("(display total) (newline)")
    fixture = work / "caps.esk"
    fixture.write_text("\n".join(source) + "\n")
    for enabled in (False, True):
        exe = work / f"caps-{int(enabled)}"
        args = [compiler, "-L" + str(compiler.parent), "-O", "0", "--dump-ir", "-o", exe, fixture]
        if enabled:
            args.insert(1, flag)
        run(args, work)
        ir = exe.with_suffix(".ll").read_text()
        # Some builds compile stdlib helpers into this same LLVM module.
        # Those variants spend the same budget as the fixture's helpers.
        definitions = re.findall(r'^define [^\n]*? @("[^"]+"|[^ (]+)\(', ir, re.M)
        counts = Counter(name.strip('"').split(".callback.", 1)[0] for name in definitions
                         if ".callback." in name)
        fixture_peak = max((counts[f"apply{i}"] for i in range(9)), default=0)
        observed = sum(counts.values()), max(counts.values(), default=0), fixture_peak
        if observed != ((64, 8, 8) if enabled else (0, 0, 0)) or run([exe], work).stdout != "729\n":
            raise RuntimeError(f"clone limits or numerical output diverged: {counts}")
    print("81 eligible calls: 64 clones, maximum 8 per helper, identical output 729", flush=True)


def replay(work):
    probe = work / "probe.esk"
    probe.write_text(source)
    for args in ([], [probe], ["-r", probe], ["-e", "1"], ["--shared-lib", probe],
                 ["--wasm", probe], ["--emit-eskb", "x.eskb", probe]):
        p = run([compiler, flag, *args], work, False)
        if p.returncode == 0 or "native executable AOT" not in p.stderr:
            raise RuntimeError(f"missing explicit mode rejection {args}: {p.stderr}")
    print("seven inapplicable invocations rejected", flush=True)
    for level in (0, 2):
        for enabled in (False, True):
            exe = work / f"probe-{level}-{int(enabled)}"
            args = [compiler, "-O", str(level), "--dump-ir", "-L" + str(compiler.parent),
                    "-o", exe, probe]
            if enabled:
                args.insert(1, flag)
            run(args, work)
            output = run([exe], work).stdout
            if output != expected:
                raise RuntimeError(f"unexpected native output {output!r}")
            ir = exe.with_suffix(".ll").read_text()
            name = "consume.callback.plus-one"
            if (("@" + name + "(") in ir) != enabled:
                raise RuntimeError("specialized clone presence disagrees with flag")
            if not enabled:
                continue
            found = re.search(r"^define [^\n]* @" + re.escape(name) +
                              r"\([^\n]*\{\n(.*?)^\}", ir, re.S | re.M)
            if not found:
                raise RuntimeError("missing specialized definition")
            body = found[1]
            sites = audit_guards(body)
            print(f"O{level}: off/on agree on outputs and effects; audited {sites} guard diamonds", flush=True)

            if level != 0:
                continue
            # Mispredict only inside the clone. The actual closure remains plus-one.
            wrong = body.replace("@plus-one", "@plus-ten")
            if wrong == body or body.count("@plus-one") != 2 * sites:
                raise RuntimeError("expected exact code comparison and fast call")
            hit_probe = body.replace("call %eshkol_tagged_value @plus-one(",
                                     "call %eshkol_tagged_value @plus-ten(")
            for label, region in (("miss", wrong), ("hit-probe", hit_probe),
                                  ("always-direct", re.sub(
                                      r"br i1 %known\.callback\w*,", "br i1 true,", wrong))):
                ll = work / (label + ".ll")
                ll.write_text(ir[:found.start(1)] + region + ir[found.end(1):])
                obj = work / (label + ".o")
                llc_bin = next(
                    (p for p in (
                        shutil.which("llc-21"),
                        shutil.which("llc"),
                        "/opt/homebrew/opt/llvm@21/bin/llc",
                        "/usr/local/opt/llvm@21/bin/llc",
                    ) if p and Path(p).is_file()),
                    None,
                )
                if llc_bin is None:
                    raise RuntimeError("llc / llc-21 not found on PATH or standard Homebrew LLVM paths")
                run([llc_bin, "-filetype=obj", "-relocation-model=pic", "-o", obj, ll], work)
                out = work / label
                run([compiler, "-L" + str(compiler.parent), "-o", out, obj], work)
                observed = run([out], work).stdout
                target = expected if label == "miss" else "14\n" + expected.split("\n", 1)[1]
                if observed != target:
                    raise RuntimeError(f"{label} gave {observed!r}, expected {target!r}")
            print("fast edge executed; wrong prediction used fallback; bypass changed 5 to 14", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("ESHKOL_PATH", str(compiler.parent.parent / "lib"))
    with tempfile.TemporaryDirectory() as directory:
        replay(Path(directory))
        check_clone_limits(Path(directory))
