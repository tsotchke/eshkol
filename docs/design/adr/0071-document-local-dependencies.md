---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - tools/certcheck/eshkol_certcheck.py
  - tests/certificates/run_parametric_map_invariance_qualification.py
  - tests/certificates/run_parametric_map_invariance_roundtrip.py
  - tests/certificates/run_map_invariance_composition_qualification.py
---
# ADR-0071: Dependencies are local to a document

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** where the checker may resolve the parent of an instance or a
compact instance.
**Supersedes:** the section "Registry of the run" of ADR-0068 and the
sentence of ADR-0070 that parametric parents keep the run scope. Those
records are not edited.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

ADR-0068 let an instance name a parent that the same invocation of the
checker had accepted in any earlier document. ADR-0070 made the premises of
a composition local to their document. Two scopes for one notion of
dependency meant that whether a document was acceptable could depend on
which other files were named before it on the command line.

## Decision

One rule for every dependency: it is a claim of the same document, it
precedes its consumer, and the checker accepted it there.

State before a document: the dependency record is empty, whatever was
checked earlier in the invocation. State after: the record is discarded.

- A parent or premise in another document, earlier or later, is
  `dependency.missing`.
- A parent or premise that was rejected or stopped in another document
  leaves no entry: it neither rejects nor stops a consumer elsewhere.
- A document that repeats a parent is checked with its own copy; the cost
  of that check is charged to that document.
- The limits `registry-entries` and `registry-residence` apply to one
  document.
- Nothing is read from or written to storage. No option widens the scope.

### Expected subject

Root and dependency semantics are unchanged (ADR-0068, ADR-0070), applied
per document: an accepted dependency-kind claim is admitted only if a root
of its own document needs it, directly or through other claims of that
document. A copy of a parent in a document where nothing needs it fails the
run with `subject.mismatch`, even if another document uses an identical
copy.

## Consequences

- A document is acceptable or not independently of the other documents of
  the invocation. Checking files together or one at a time gives the same
  verdict for every claim.
- A consumer that distributed a parent once and instances separately must
  now place the parent in each document that uses it. The parent's bytes
  and check are paid per document; the economics of ADR-0068 instances are
  per document accordingly.

## Compatibility

A run that named a parent in one file and its instances in a later file was
accepted and is now rejected with `dependency.missing`. No other verdict
changes. No claim encoding changes.
