#!/usr/bin/env python3
"""Emit the Unicode 16.0.0 case-fold/decimal tables used by unicode.cpp.

The generated C++ block is intentionally printed, not written: table updates
must go through review.  CPython's bundled UCD is accepted only when its
version is exactly the pinned published UCD version.
"""
import unicodedata

UCD_VERSION = "16.0.0"
if unicodedata.unidata_version != UCD_VERSION:
    raise SystemExit(
        f"need CPython UCD {UCD_VERSION}, got {unicodedata.unidata_version}"
    )

singles = []
expansions = []
expansion_scalars = []
decimal_ranges = []

for codepoint in range(0x110000):
    if 0xD800 <= codepoint <= 0xDFFF:
        continue
    character = chr(codepoint)
    folded = tuple(map(ord, character.casefold()))
    if folded != (codepoint,):
        if len(folded) == 1:
            singles.append((codepoint, folded[0]))
        else:
            offset = len(expansion_scalars)
            expansion_scalars.extend(folded)
            expansions.append((codepoint, offset, len(folded)))
    if unicodedata.decimal(character, None) is not None:
        decimal_ranges.append(codepoint)

def ranges(values):
    if not values:
        return
    first = previous = values[0]
    for value in values[1:]:
        if value == previous + 1:
            previous = value
            continue
        yield first, previous
        first = previous = value
    yield first, previous

print("/* Generated from CPython unicodedata 16.0.0. */")
print("static const UnicodeFoldPair kUnicodeFoldSingles[] = {")
for source, target in singles:
    print(f"    {{0x{source:04X}u, 0x{target:04X}u}},")
print("};")
print("static const uint32_t kUnicodeFoldExpansionScalars[] = {")
for index in range(0, len(expansion_scalars), 12):
    row = expansion_scalars[index : index + 12]
    print("    " + ", ".join(f"0x{value:04X}u" for value in row) + ",")
print("};")
print("static const UnicodeFoldExpansion kUnicodeFoldExpansions[] = {")
for source, offset, length in expansions:
    print(f"    {{0x{source:04X}u, {offset}, {length}}},")
print("};")
print("static const UnicodeDecimalRange kUnicodeDecimalRanges[] = {")
for first, last in ranges(decimal_ranges):
    print(f"    {{0x{first:04X}u, 0x{last:04X}u}},")
print("};")
