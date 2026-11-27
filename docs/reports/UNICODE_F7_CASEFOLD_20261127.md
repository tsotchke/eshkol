# F7 Unicode case-fold contract

Implementation branch: `codex/unicode-f7-20261127`, based on
`b112ce582badc21b501cdf6d023b37fa7853cbf2` in the locked Sukkah worktree
`/Volumes/Sukkah/wt-v140-unicode-f7-20261127`.

Unicode data is pinned to published Unicode 16.0.0. The checked-in table was
generated from CPython `unicodedata` 16.0.0; regenerate/review its C++ block
with `scripts/generate_unicode_casefold_table.py`, which refuses another UCD
version. No locale or libc case conversion is used.

The shared C ABI now provides simple character foldcase, full casefold mapping
(including expansions), decimal Nd values, bounded UTF-8 casefold comparison,
and arena-backed bounded UTF-8 casefold strings. LLVM native lowering and the
VM extension both use those helpers. `char-foldcase` remains simple (U+00DF
stays U+00DF), while `string-foldcase` and `string-ci=?` expand U+00DF to
`ss`; supplementary scalars and embedded NULs use explicit byte lengths.

Direct evidence:

* `unicode_casefold_test.cpp`: full scalar-range fold idempotency, U+00C4,
  U+00DF, Deseret supplementary mapping, U+1F600 identity, Arabic-Indic and
  fullwidth decimal values, plus bounded UTF-8 comparison.
* `unicode_casefold_contract_test.esk`: representative language-level vectors
  for native/VM parity, expansion, supplementary, unchanged, and comparisons.

ICC doctor reported the registered `eshkol` derived stores stale (search store
and substrate); no ICC result was treated as absence. The slow full CMake
configure was stopped after it exceeded the bounded validation window. LLVM
codegen and runtime string translation units passed focused syntax checks; the
existing unrelated `TensorCodegen` standalone syntax check remains outside
this change.
