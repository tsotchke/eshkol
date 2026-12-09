---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - tools/certcheck/eshkol_certcheck.py
  - tests/certificates/run_map_invariance_composition_qualification.py
  - tests/certificates/run_map_invariance_stress.py
---
# ADR-0072: Reporting the work of refused and stopped claims

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** one checker option, `--report-work`. No verdict, claim encoding
or limit changes.
**Depends on:** ADR-0066 (accounting), ADR-0070, ADR-0071.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

The checker charges every unit of work to the claim and to the aggregate
budget of its document as the work is done, so a claim that is rejected or
stopped has already paid for what it consumed. The verdict line printed
the counters only for an accepted claim. A short false claim can consume
millions of units before its rejection, and that cost was enforced but not
visible.

## Decision

With `--report-work` the checker prints, after the verdict line of every
claim:

```
    WORK claim_work=N claim_term_products=N document_work=N
```

and after the last claim of every document:

```
  WORK document_work=N document_term_products=N largest_claim_residence=N largest_record_residence=N
```

- `claim_work` is the difference of the document's aggregate work before
  and after the claim, whatever the verdict. For an accepted claim it
  equals the `work=` of its verdict line.
- `document_work` is the sum over the claims of the document. It is the
  quantity the `document-work` limit bounds.
- `largest_claim_residence` is the largest residence estimate any one claim
  reached; `largest_record_residence` the largest size the dependency
  record of ADR-0071 reached during the document. Both are the checker's
  estimates for polynomial arithmetic.

Without the option the output is byte-identical to before.

## What the figures do not cover

- Reading and parsing the document, and verifying the evidence identifier
  and hash of each claim, are not counted in work units. They are bounded
  by the document byte limit and the claim byte limit.
- The residence estimates do not include the parsed document. The resident
  set of the process for a document near the byte limit is dominated by it
  (about ten times the encoded size in the measured cases). The
  address-space cap `--memory-limit-mib` is the control for that; a
  document that cannot be checked under the cap ends as INCONCLUSIVE.
- A claim of a kind without accounting reports zero.

## Compatibility

Additive. Default output unchanged.
