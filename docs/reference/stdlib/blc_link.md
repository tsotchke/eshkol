---
kind: reference
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/blc_link.esk
  - scripts/run_blc_link_gate.sh
  - verification/blc-link/Link.lean
---
# Packed BLC terms and linking

`(require core.blc_link)` packs `core.blc` terms into octets and composes two
closed packed terms without their source.

```scheme
(blc-closed? term)        ; #t when no variable escapes the term
(blc-link p q)            ; (lam (app q (app p (var 1)))), p and q closed
(blc8-pack term)          ; term -> list of integers 0..255
(blc8-read-frame bytes)   ; -> (term . following-bytes) or #f
(blc8-artifact bytes)     ; -> closed term or #f
(blc8-link first second)  ; -> packed link or #f
```

A packed term is the `blc-encode` bit string written most significant bit
first, with the final octet padded. `blc8-pack` pads with zeros.
`blc8-read-frame` reads one term from the front, ignores the bits left in that
term's final octet whatever their value, and returns the octets after it.
`blc8-artifact` is stricter: it accepts exactly one frame holding a closed
term and refuses any following octet.

```scheme
(blc8-pack blc-I)                    ; (32)
(blc8-link '(32) '(12))              ; (16 201 64)
(blc8-read-frame '(32 7 255))        ; ((lam (var 1)) 7 255)
(blc8-artifact '(32 0))              ; #f, trailing octet
(blc8-artifact '(128))               ; #f, (var 1) is open
```

Applied to any argument `x`, `(blc-link p q)` takes one normal-order step to
`(app q (app p x))`. Its encoding is exactly eight bits longer than the
encodings of `p` and `q` together. Packed sizes in octets need not add,
because each packed term carries up to seven padding bits.

## Refusal

The three `blc8-` readers return `#f` for a list holding anything other than
integers 0..255, an improper list, a truncated or empty input, and, for
`blc8-artifact` and `blc8-link`, an open term or a trailing octet. They do not
signal an error for malformed data. `blc-link` signals an error when either
argument is not a closed term. `blc8-pack` accepts open terms and signals
`blc-encode`'s error for a value that is not a term.

## Evidence

The Lean development in
[verification/blc-link](../../../verification/blc-link/README.md) defines the
same operations on a zero-based term model and proves closure of the link, the
one-step composition, the eight-bit law, framing and refusal of trailing
input. It also generates
[2,816 expected rows](../../../tests/fixtures/blc/link-rows.txt). The gate
checks this module against every row and against hand-written cases, on JIT
and AOT with identical output:

```sh
BUILD_DIR=build bash scripts/run_blc_link_gate.sh
```

Agreement is established on that corpus. The Lean theorems are not proved of
this implementation. Inputs are held as lists and strings in memory; no size
limit is enforced and no resource bound is claimed.
