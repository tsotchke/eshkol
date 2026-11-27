#!/usr/bin/env python3
"""Compare the C Unicode API with Unicode 16.0.0 for every scalar value."""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path

SOURCES = {
    "CaseFolding.txt": "6f1f9c588eb4a5c718d9e8f93b782685e5c7fec872cf05e8e6878053599e09bb",
    "UnicodeData.txt": "ff58e5823bd095166564a006e47d111130813dcf8bf234ef79fa51a870edb48f",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ucd-dir", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    opts = parser.parse_args()
    data = {}
    for name, digest in SOURCES.items():
        source = (opts.ucd_dir / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != digest:
            parser.error(f"Unicode 16.0.0 {name} failed its source digest check")
        data[name] = source.decode("utf-8").splitlines()

    simple, full, decimal = {}, {}, {}
    for row in data["CaseFolding.txt"]:
        record = row.split("#", 1)[0].strip()
        if record:
            cp, kind, destination, _ = record.split(";")
            values = tuple(int(part, 16) for part in destination.split())
            if kind.strip() in {"C", "S"}:
                assert len(values) == 1
                simple[int(cp, 16)] = values[0]
            if kind.strip() in {"C", "F"}:
                full[int(cp, 16)] = values
    for row in data["UnicodeData.txt"]:
        fields = row.split(";")
        if fields[2] == "Nd":
            decimal[int(fields[0], 16)] = int(fields[6])
    library = ctypes.CDLL(str(opts.library.resolve()))
    library.eshkol_unicode_casefold.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
    library.eshkol_unicode_casefold.restype = ctypes.c_int
    library.eshkol_unicode_simple_foldcase.argtypes = [ctypes.c_uint32]
    library.eshkol_unicode_simple_foldcase.restype = ctypes.c_uint32
    library.eshkol_unicode_decimal_value.argtypes = [ctypes.c_int64]
    library.eshkol_unicode_decimal_value.restype = ctypes.c_int
    buffer = (ctypes.c_uint32 * 3)()
    errors = {"full": 0, "simple": 0, "decimal": 0}
    examples = []
    checked = 0
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        checked += 1
        length = library.eshkol_unicode_casefold(cp, buffer)
        folded = tuple(buffer[:length]) if 1 <= length <= 3 else ("invalid length", length)
        for name, actual, expected in (
            ("full", folded, full.get(cp, (cp,))),
            ("simple", library.eshkol_unicode_simple_foldcase(cp), simple.get(cp, cp)),
            ("decimal", library.eshkol_unicode_decimal_value(cp), decimal.get(cp, -1)),
        ):
            if actual != expected:
                errors[name] += 1
                if len(examples) < 16:
                    examples.append({"scalar": f"U+{cp:04X}", "property": name,
                                     "actual": actual, "expected": expected})
    result = {"ucd": "16.0.0", "scalars_checked": checked, "simple_mappings": len(simple),
              "full_mappings": len(full), "decimal_digits": len(decimal), "errors": errors,
              "source_sha256": SOURCES, "library_sha256": hashlib.sha256(opts.library.read_bytes()).hexdigest(),
              "examples": examples}
    if opts.output:
        opts.output.write_text(json.dumps(result, indent=2) + "\n")
    print(checked, "Unicode scalars;", len(decimal), "Nd;", "mismatches", errors)
    return 1 if any(errors.values()) else 0


if __name__ == "__main__":
    raise SystemExit(main())
