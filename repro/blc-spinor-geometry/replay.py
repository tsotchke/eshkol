"""Run the packed geometry program through Eshkol on independent input streams."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
DIGEST = "f266102624b89e939a4cc2bb4e7f00cd67034dd622ac735b69492ad2588c2f64"
A, B, C = (1, 0, 0, 0), (1, 0, 1, 0), (1, 0, 0, 1)


def sexp(values):
    return "(" + " ".join(map(str, values)) + ")"


def request(op, *states):
    return sexp([op] + [abs(n) + 128 * (n < 0) for x in states for n in x])


def response(*fields):
    data = []
    for n in fields:
        data.extend([1 if n > 0 else 255] * abs(n))
        data.append(0)
    return "normal " + sexp(data)


CASES = [
    ("north pole", request(0, A), response(0, 0, 1, 1)),
    ("X axis", request(0, B), response(2, 0, 0, 2)),
    ("Y axis", request(0, C), response(0, 2, 0, 2)),
    ("forward", request(32, A, B, C), response(1, 1, 4)),
    ("reverse", request(32, A, C, B), response(1, -1, 4)),
    ("north chart", request(64, C), response(0, 1, 1)),
    ("south chart", request(96, C), response(0, -1, 1)),
    ("singular chart", request(96, A), response(0, 0, 0)),
    ("Born", request(128, A, B), response(1, 2)),
    ("reference", request(160, B, (-1, 0, -1, 0)), response(-2, 0)),
    ("transport", request(192, A, B, C), response(1, -1, 4)),
    ("endpoint", request(224, A, B, C), response(0, 0, 2, 2)),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True, type=Path)
    args = parser.parse_args()
    image = (ROOT / "blc-spinor-geometry.blc8").read_bytes()
    if hashlib.sha256(image).hexdigest() != DIGEST:
        raise SystemExit("packed term digest mismatch")
    payload = sexp(image) + "\n" + sexp(row[1] for row in CASES) + "\n"
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work) / "observe"
        subprocess.run([args.compiler.resolve(), "--no-stdlib", "-O0", "-o",
                        binary, ROOT / "observe.esk"], check=True, timeout=300)
        jit = subprocess.check_output(
            [args.compiler.resolve(), "--no-stdlib", "-O0", "-r", ROOT / "observe.esk"],
            text=True, input=payload, timeout=600)
        aot = subprocess.check_output([binary], text=True, input=payload, timeout=600)
        if jit != aot:
            raise SystemExit(f"JIT/AOT mismatch: {jit!r} vs {aot!r}")
        lines = aot.splitlines()
        if len(lines) != len(CASES):
            raise SystemExit(f"unexpected output: {lines!r}")
        for (name, _, expected), line in zip(CASES, lines):
            print(name, line)
            if line != expected:
                raise SystemExit(f"{name}: expected {expected}")
    print("BLC spinor geometry: PASS")


if __name__ == "__main__":
    main()
