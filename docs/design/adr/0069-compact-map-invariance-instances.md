---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/parametric_map_invariance.esk
  - tools/certcheck/eshkol_certcheck.py
  - tests/stdlib/parametric_map_invariance_test.esk
  - tests/certificates/run_parametric_map_invariance_roundtrip.py
  - tests/certificates/run_parametric_map_invariance_qualification.py
---
# ADR-0069: Compact map-invariance instances

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** one certificate kind, `polynomial_map_invariance_compact_instance`:
the evidence of an ADR-0068 instance without the stated proposition.
**Depends on:** ADR-0068, ADR-0067.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

An ADR-0068 instance carries the concrete proposition and the means of
deriving it. The checker derives the proposition anyway, to compare. For a
proposition that is large relative to its substitution the stated copy is
most of the claim.

## Decision

```
kind     polynomial_map_invariance_compact_instance
inputs   schema       "polynomial_map_invariance_compact_instance.v1"
output   the constant true
witness  parent       {evidence, subject, schema}     as ADR-0068
         substitution one exact rational per parent parameter
```

Checker rule: resolve the parent, read the substitution, find every
assumption zero at it, instantiate the parent's map, encode the derived
ring, observables and map canonically as the inputs of a
`polynomial_map_invariance.v1` claim, and compute the subject identifier of
that object. The subject is therefore that of the direct claim and of the
expanded instance about the same observables and map.

The derived proposition is admitted only if it would be admissible as
stated: after encoding it is read back through the validation and limits
of ADR-0067. A derived coefficient longer than the input coefficient limit
is `resource.input-coefficient-bits`.

A claim of this kind that states a proposition, a subject or a flag is
malformed.

### What compact evidence does and does not say

The claim does not say what it is about. Its subject exists only as the
result of this checker's derivation in a run that holds the parent. Two
consequences:

- Admission needs an independently supplied expectation. Under
  `--expect-subject` the derived identifier is compared with the expected
  one exactly as for stated propositions. Without an expectation an
  accepted compact instance establishes that some member of the family is
  invariant and reports which; the consumer has not asked for anything.
- `subject_of` for a compact claim needs the registry of the run that
  accepted it.

Dependency outcomes, limits, accounting and the treatment of the parent
under `--expect-subject` are those of ADR-0068.

## Limitations

- A consumer that wants to read the concrete map must instantiate the
  parent itself or use an expanded instance.
- The derived proposition is rebuilt and re-encoded at every check; the
  saving is in bytes transported and hashed, not in arithmetic.

## Compatibility

No existing verdict changes. `subject_of` takes an optional registry. One
duplicated witness-shape test in the expanded instance check was removed;
the remaining one reports the same identifier.
