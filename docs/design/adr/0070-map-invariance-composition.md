---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/map_invariance_composition.esk
  - tools/certcheck/eshkol_certcheck.py
  - tests/stdlib/map_invariance_composition_test.esk
  - tests/certificates/run_map_invariance_composition_roundtrip.py
  - tests/certificates/run_map_invariance_composition_qualification.py
---
# ADR-0070: Composition of map-invariance evidence

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** one certificate kind, `polynomial_map_invariance_composition`,
and the checker's record of the concrete map-invariance propositions it
accepted in the current document.
**Depends on:** ADR-0067, ADR-0068, ADR-0069.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

If `g o T = g` and `g o U = g` then `g o (U o T) = g`: substitution is a
ring homomorphism, so `(g o U) o T = g o T = g`. A direct claim about the
composite makes the checker expand `g o (U o T)`, whose cost grows with the
degree of `g`. With both premises already accepted, only the composite map
needs to be formed.

## Decision

```
kind     polynomial_map_invariance_composition
inputs   schema       "polynomial_map_invariance_composition.v1"
         proposition  the inputs object of a polynomial_map_invariance.v1
                      claim about the composite map W
output   the constant true
witness  first        {evidence, subject}   the map applied first  (T)
         second       {evidence, subject}   the map applied second (U)
```

Checker rule. Read the proposition under the validation and limits of
ADR-0067. Resolve both premises. Require that the variables and the ordered
list of observables of each premise are those of the proposition. Form
`W_k = U_k(T_1, ..., T_n)` for every component and require equality with
the stated map. `g o W` is not formed.

The subject is that of the stated proposition: the same identifier as a
direct claim, an instance or a compact instance about the same observables
and map.

### Premises

A premise is an accepted claim of the kinds `polynomial_map_invariance`,
`polynomial_map_invariance_instance`,
`polynomial_map_invariance_compact_instance` or
`polynomial_map_invariance_composition`, whatever the route by which it was
established. A parametric parent is not a premise.

- **Scope.** The checker records the proposition of every accepted concrete
  claim of the current document and discards the record when the document
  ends. A premise must precede the composition in the same document.
  Parametric parents keep the run scope of ADR-0068. Nothing is kept
  between runs.
- **Order.** A premise is named by evidence identifier and must already be
  checked, so dependencies are ordered and acyclic by construction.
- **Outcomes.** Absent: `dependency.missing`. Presented and rejected:
  `dependency.rejected`. Stopped at a limit, or accepted while its
  proposition could not be held within the record's residence limit:
  `dependency.inconclusive`. Accepted about another subject than the one
  named: `dependency.subject-mismatch`. An accepted record is never replaced
  by a later claim under the same identifier.
- **Depth.** Direct and instantiated evidence has depth 1; a composition
  one more than its deeper premise. Beyond 16:
  `resource.dependency-depth`.
- **Accounting.** The work of forming the composite is charged to the claim
  and to the aggregate budget of its document, as for every accounted kind.
  The record's residence counts against `registry-residence`.

### Admission under `--expect-subject`

A claim about the expected subject is a root. Every other accepted claim of
a concrete map-invariance kind is reported as `DEPENDENCY` and admitted
only if a root needs it, directly or through other claims; otherwise the
run fails with `subject.mismatch`. A premise never establishes the expected
subject for the composition that names it, and a composition whose subject
is not expected does not make its premises necessary.

### Failure identifiers added

`invalid.premise-mismatch`, `invalid.composite-mismatch`,
`resource.dependency-depth`.

## Limitations

- Both premises must be about exactly the observables of the proposition,
  in the same order. Restricting a premise to a sublist of its observables
  is not derived here.
- The stated composite is subject to the input limits of ADR-0067; its
  degree bound is the product of the premises' degrees.
- Composition is binary. A product of k maps needs k - 1 claims.

## Compatibility

Without `--expect-subject` no existing verdict changes. Under it, an
accepted concrete map-invariance claim about another subject was reported
at once as `SUBJECT-MISMATCH`; it is now reported as `DEPENDENCY` and
settled when the run ends. The run fails in the same cases unless an
admitted composition depends on the claim. The certificate gate has 43
entries (was 38).
