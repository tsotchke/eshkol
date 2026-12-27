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

## How far should trust in a premise extend?

Consider a file containing an instance whose family is in another file.
A process-wide cache would let callers send the family once, but checking
the instance alone would then depend on what the process had already
read. Another option is a persistent store with explicit retention,
versioning and invalidation rules.

The proposed implementation starts with an empty record for each
document. Each premise must identify earlier evidence accepted in that
document. The checker discards the record at the end. Repeating a family
across documents costs space and verification work each time. In return,
reordering the documents cannot change which premises are available.

A subject filter raises a separate question. A proof of a composite
usually needs propositions about other maps. The checker permits those
premises only when a result for the requested subject actually depends
on them. Adding an unrelated true claim still fails admission.

The question for review is whether each document should remain independently
checkable even when many documents share an expensive family proof.
