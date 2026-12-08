---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/polynomial_map_invariance.esk
  - lib/core/canonical_polynomial.esk
  - lib/core/ring.esk
  - lib/core/certificate.esk
  - tools/certcheck/eshkol_certcheck.py
  - tests/stdlib/polynomial_map_invariance_test.esk
  - tests/certificates/run_polynomial_map_invariance_roundtrip.py
  - tests/certificates/run_polynomial_map_invariance_corpus.py
  - tests/certificates/run_polynomial_map_invariance_qualification.py
  - tests/certificates/requirements-qualification.txt
---
# ADR-0067: Polynomial-map invariance certificates

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** one new certificate kind, `polynomial_map_invariance`: a polynomial
map leaves each of an ordered list of polynomial observables unchanged.
**Depends on:** ADR-0066 (subject identity, expected-subject admission, the
inconclusive verdict, resource accounting), ADR-0047, `core.ring`.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

ADR-0066 certifies that a derivation maps an ideal into itself. A program
transformation that is applied once, as a finite step, needs a different
proposition: that a quantity computed after the step equals the quantity
computed before it. Three propositions are close and none implies another.

| Proposition | Kind | Statement |
|---|---|---|
| A derivation preserves an ideal | `ideal_invariance` (ADR-0066) | X(I) ⊆ I |
| A finite polynomial map preserves an ideal | not provided | T*(I) ⊆ I |
| A finite polynomial map preserves an observable | `polynomial_map_invariance` (this record) | g ∘ T = g |

- X = (−y, x) preserves the ideal of x² + y² − 1, and the Euler step
  T = (x − y/10, y + x/10) built from X does not preserve x² + y².
- T = (2x, 2y) maps the ideal ⟨x, y⟩ into itself and changes the observable
  x + y.
- T = (y, x) preserves the observable x + y and does not map ⟨x⟩ into itself.

Evidence for one of them is not admitted as evidence for another: the kind
is part of the subject identifier.

## Decision

### Claim

```
kind     polynomial_map_invariance
inputs   schema       "polynomial_map_invariance.v1"
         ring         {coefficients: "Q", variables: [names]}
         observables  [g_1 .. g_m]   canonical term lists, m >= 1, order significant
         map          [T_1 .. T_n]   canonical term lists; T_k is the image of variable k
output   the constant true
witness  {}
```

The proposition is: for every i, g_i(T_1, …, T_n) = g_i in Q[x_1..x_n].

The witness is empty and must be empty. The checker substitutes the map
into each observable itself and requires the difference to have no terms. A
claim that carries a composition, a Boolean, an inverse or a domain is
rejected as malformed: there is no field through which a producer could
supply part of the answer.

Canonical term lists, coefficient encoding and the refusal of non-canonical
input are those of ADR-0066.

### Subject

The subject identifier is that of ADR-0066 computed over this kind and these
inputs: ring, ordered variables, ordered observables and map. The label is
outside it. Reordering the observables, renaming or permuting the variables,
or replacing the map by another map under which the same observables are
also invariant gives a different subject. `--expect-subject` now applies to
every kind that has a subject; an accepted claim of one kind never
establishes a subject of another.

Evidence of other forms for the same proposition is intended to carry the
same subject identifier. None exists yet.

### Limits

The per-claim and per-document limits of ADR-0066 apply unchanged, with the
observables counted against `generators`. One limit is added:

| Limit | Identifier | Value |
|---|---|---|
| Degree of an observable times the degree of the map | `composition-degree` | 64 |

Powers of the map's components are computed once per component and
exponent, each multiplication is charged as in ADR-0066, and the table of
powers counts toward estimated residence until the composition is complete.
The document's aggregate work and term-product limits now sum the claims of
both kinds. The fourteen earlier kinds remain outside the work counter.

All values are provisional. They state when the checker stops; they are not
a guarantee of time or memory.

### Producer

`core.polynomial_map_invariance` provides
`certify-polynomial-map-invariance`, `polynomial-map-invariance-subject-id`
and `polynomial-map-invariance-inputs`. It composes with the evaluation
homomorphism of `core.ring` and writes a claim only when every difference is
zero. `core.canonical_polynomial` holds the term-list encoding and the
subject-identifier rule for producers.

## Limitations

- Polynomial maps only. A map with a denominator is refused
  (`unsupported.rational-map`). A reciprocal scaling such as (a·q, k/a) is
  admitted only with a and 1/a both given as rational constants; that the
  two constants are inverse is not part of this claim, and where the
  invariance depends on it the composition fails unless they are.
- Rational maps need denominator and domain obligations and are a separate
  kind, not specified here.
- Equality is in the polynomial ring. Invariance on a variety only (g ∘ T − g
  in an ideal) is not expressible.
- No parameters: each concrete map is its own claim. Parametric evidence and
  instantiation are a separate decision record.
- Composition of two accepted claims is certified only by a third claim
  about the expanded composite map.
- `core.ideal_invariance` keeps its own copy of the encoding that
  `core.canonical_polynomial` now provides; it was left unchanged so that the
  qualified state of ADR-0066 is not disturbed.

## Compatibility

- Existing kinds: verdicts unchanged.
- `ideal_invariance`: the aggregate document limits now also count
  `polynomial_map_invariance` claims of the same document. Wording of the
  `subject.unestablished` detail no longer names a kind.
- The certificate gate has 33 entries (was 28).

## Verification

`tests/stdlib/polynomial_map_invariance_test.esk` (producer, JIT and AOT),
the round trip, the stored corpus replay, and the sympy qualification,
which are registered as six CTest entries; five are gate entries.
