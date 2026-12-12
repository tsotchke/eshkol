---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - tools/certcheck/eshkol_certcheck.py
  - lib/core/ideal_invariance.esk
---
# Which proposition does a certificate establish?

This note explains a design choice in the proposed invariance checker.
It extends the [certificate model](adr/0047-certificates-and-independent-checker.md).
The [reference](../reference/stdlib/certificate.md#reading-invariance-certificates)
gives the formats and command-line behavior.

## The consumer's question

Suppose a consumer asks whether a particular field preserves the unit
circle. Doubling the field also preserves the circle. An independent
arithmetic check can accept either certificate, yet the second answers a
different question.

An evidence identifier covers the claim, including its label and witness.
Requiring a particular evidence identifier would also exclude another
valid cofactor matrix for the requested field. Instead the consumer can
compute a subject identifier from the intended proposition and give that
identifier to the checker. The checker still has to verify the evidence.

This separation leaves two boundaries explicit. Matching the subject
does not establish that compiled code implements the field. The caller
decides whether a verified result permits any action. If verification
stops at a limit, that caller has no mathematical verdict to act on.
