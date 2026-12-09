---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - tools/certcheck/eshkol_certcheck.py
  - tests/certificates/run_map_invariance_stress.py
---
# ADR-0073: The resource boundary of certificate admission

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** documentation of what each resource control of the checker
bounds and what it does not. No code, verdict, limit or charge changes.
**Depends on:** ADR-0066 (accounting), ADR-0071, ADR-0072.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

The checker has three kinds of resource control. Qualification showed that
they had been read as one: a statement that a check "is contained in 512
MiB" was set beside a measured resident set of 611 MiB. Both figures were
correct and described different runs. This record separates the controls.

## The three controls

| Control | Bounds | Does not bound |
|---|---|---|
| Work units and term products, per claim and per document | The polynomial arithmetic the checker performs, counted deterministically | Processor time; parsing; identifier and hash verification |
| Residence estimates, per claim and for the dependency record | The polynomials the checker holds while checking one claim, and the propositions it keeps for later claims of the document | The parsed document; the interpreter; allocator overhead |
| Document byte and claim-count limits | The size of what is read | The memory needed to hold it once parsed |
| Address-space cap (`--memory-limit-mib`) | The memory of the whole process, enforced by the operating system | Nothing within the process is exempt |

## Parsed-document memory

A document is read and parsed whole before any claim is checked. In the
measured cases the resident set of the process is about ten times the
encoded size of the document:

| Document | Encoded size | Largest record residence estimate | Resident set, no cap |
|---|---|---|---|
| 32 premises of 4096 terms | 9.0 MB | 29.3 MiB | 147 MiB |
| 200 premises of 4096 terms | 55.3 MB | 63.2 MiB | 611 MiB |
| 232 premises of 4096 terms | 63.9 MB | 63.2 MiB | 688 MiB |

A document within the 64 MiB byte limit can therefore need about 690 MiB.
No internal estimate accounts for this, and none is intended to.

## Consequences for the qualification contract

- The address-space cap is the only control that bounds the memory of the
  process. It is part of the qualification contract, not a convenience: a
  deployment that needs a memory bound must run the checker under it.
- Containment under the cap means: the check never exceeds the cap and
  never returns a verdict different from the uncapped check. A check that
  cannot complete under the cap ends as INCONCLUSIVE with exit status 3.
  It does not mean that every admissible document can be checked under
  any particular cap.
- Work units are an admission accounting model. They are deterministic and
  identical across hosts. They are not a calibrated prediction of time:
  measured time per unit ranges from about 80 ns to about 2,000 ns across
  the stress cases, and the charge for decimal encoding is about fifteen
  times higher per unit of time than the charge for validation. The
  charges are left as they are; changing one changes which claims reach a
  limit and is a limits decision.

## Not decided here

Reading a document incrementally, so that the memory of the process is
bounded by the largest claim and the dependency record rather than by the
whole document, would make the internal estimates and the resident set
comparable. It changes when a malformed later claim is detected and what
a refusal for document size means. It requires its own specification and
is not part of the certificate kinds.
