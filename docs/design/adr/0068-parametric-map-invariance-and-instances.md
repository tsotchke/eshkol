---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/parametric_map_invariance.esk
  - lib/core/polynomial_map_invariance.esk
  - lib/core/canonical_polynomial.esk
  - tools/certcheck/eshkol_certcheck.py
  - tests/stdlib/parametric_map_invariance_test.esk
  - tests/certificates/run_parametric_map_invariance_roundtrip.py
  - tests/certificates/run_parametric_map_invariance_corpus.py
  - tests/certificates/run_parametric_map_invariance_qualification.py
---
# ADR-0068: Parametric map invariance and certified instances

**Status:** Proposed (2026-12-09)
**Date:** 2026-12-09
**Scope:** two certificate kinds. `parametric_map_invariance` states an
invariance once for a family of maps. `polynomial_map_invariance_instance`
establishes the proposition of ADR-0067 for one member of the family by
reference to that statement. Also: a claim that depends on another claim,
and the outcomes of a dependency.
**Depends on:** ADR-0067, ADR-0066.

`since` is the release tag the build tree reports for the revision this was
written against. It is not a statement about which release will ship it.

## Context

ADR-0067 certifies g ∘ T = g for one concrete map by expanding the
composition. A transformation that is applied many times with different
constants (a rescaling with a different factor at each step) is then
expanded and checked once per step, although one polynomial identity in the
constants covers every step.

Two things are needed: a claim whose statement has parameters, and a way to
use an accepted claim as evidence for another without trusting whoever
presents it.

## Decision

### Parent: `parametric_map_invariance`

Ring Q[θ_1..θ_p, x_1..x_n], parameters first.

    g_i(T_θ(x)) − g_i(x) = Σ_k M_ik(θ, x) · h_k(θ)      for every i

```
inputs   schema       "parametric_map_invariance.v1"
         ring         {coefficients: "Q", parameters: [..], variables: [..]}   names distinct across both
         assumptions  [h_1 .. h_K]   polynomials in the parameters only; each means h_k = 0; K may be 0
         observables  [g_1 .. g_m]   polynomials in the variables only, m >= 1
         map          [T_1 .. T_n]   polynomials in parameters and variables
output   the constant true
witness  cofactors    m rows of K polynomials M_ik
```

The checker forms each composition itself, with every parameter mapped to
itself, and requires the stated combination to have no terms. The identity
holds for all values of the parameters. It says g ∘ T = g only where every
h_k vanishes.

An assumption that is not a polynomial equality in the parameters is
`unsupported.assumption`. A sign condition cannot be used by a polynomial
identity and needs a different certificate.

### Instance: `polynomial_map_invariance_instance`

```
inputs   schema       "polynomial_map_invariance_instance.v1"
         proposition  the inputs object of a polynomial_map_invariance.v1 claim, concrete
output   the constant true
witness  parent       {evidence: claim id, subject: subject id, schema: "parametric_map_invariance.v1"}
         substitution one exact rational per parent parameter, in the parent's order
```

Checker rule, in this order:

1. Seal, shape and canonical form of the proposition.
2. The parent schema version is one this instance version admits (v1 admits
   `parametric_map_invariance.v1` only).
3. The parent is resolved in the registry of the run (below) and its subject
   identifier equals the one named.
4. The substitution has one canonical rational per parameter.
5. Every assumption, evaluated at the substitution, is exactly zero.
6. The checker instantiates the parent's map at the substitution and
   compares variables, observables and map with the proposition, term for
   term. Nothing is normalized to help.

No instantiated text, no composition and no statement that the assumptions
hold is carried by the claim; a claim that carries one is malformed.

Soundness adds one line to the trusted base: evaluation at rational
parameter values is a ring homomorphism Q[θ, x] → Q[x].

### One subject, two forms of evidence

The subject identifier of an instance is computed over the kind
`polynomial_map_invariance` and the proposition. It therefore equals the
subject identifier of a direct ADR-0067 claim about the same observables and
map. The parent reference and the substitution are evidence, as cofactors
are in ADR-0066: how a proposition was established is not part of what it
is. `--expect-subject` admits either form for the requested proposition and
neither for any other.

| Identifier | Covers |
|---|---|
| Subject | the proposition |
| Evidence (claim id) | one sealed claim: proposition, label and witness |

A parent has a subject of its own, used only to bind an instance to the
family it names. A parent establishes no concrete proposition.

### Dependency claims and root claims under `--expect-subject`

A root claim is an accepted claim about the expected subject. A dependency
claim is one that another claim resolved. Under `--expect-subject`:

| Accepted claim | Treatment |
|---|---|
| About the expected subject | admitted; establishes the subject |
| A claim that an admitted claim depends on, directly or through other claims | reported as `DEPENDENCY`; admitted as such; never establishes the subject, even when the expected identifier is its own |
| A parent that no admitted claim depends on | `subject.mismatch`; the run fails |
| A concrete claim about another subject that no admitted claim depends on | `subject.mismatch`; the run fails |

Whether a claim is a necessary dependency is known only when the run ends,
so its mismatch is reported then. A parent-only run fails twice: the parent
is unrelated and nothing establishes the subject. A rejected or stopped
dependency admits nothing. Without `--expect-subject` nothing changes.

### Registry and dependency outcomes

A registry exists for the duration of one checker invocation. It holds the
outcome of every `parametric_map_invariance` claim checked so far, by claim
id. Nothing is read from or written to storage. A claim id identifies
evidence; it does not establish it.

| Rule | Statement |
|---|---|
| Order | A parent must be checked before its instance: earlier in the same document, or in a document earlier on the command line. The dependency relation is therefore acyclic and topologically ordered by construction |
| Depth | One. A parent has no dependencies; an instance is never a parent |
| Duplicates | Each presentation of a parent is checked and charged to its document. The registry keeps one entry |
| Replacement | An accepted entry is never replaced. A rejected or stopped entry is replaced when the same id is later accepted |
| Two parents, one subject | Two entries. An instance names one by claim id |

| Identifier | Condition | Verdict |
|---|---|---|
| `dependency.missing` | no parametric claim with that id was checked earlier in this run | REJECTED |
| `dependency.rejected` | it was checked and rejected | REJECTED |
| `dependency.inconclusive` | its check stopped at a limit | INCONCLUSIVE |
| `dependency.subject-mismatch` | it was accepted and is about another subject than the one named | REJECTED |
| `unsupported.parent-schema` | parent schema version not admitted | REJECTED |
| `invalid.substitution` | wrong number of values, or a value not a canonical rational | REJECTED |
| `invalid.assumption-undischarged` | an assumption is not zero at the substitution | REJECTED |
| `invalid.instantiation-mismatch` | the proposition is not the instantiated parent | REJECTED |

An absent parent and a parent whose check stopped are different conditions:
the first is a defective evidence package, the second a limit reached.
Neither admits anything, and neither establishes a subject.

### Limits

Those of ADR-0067, with parameters counted as variables and assumptions
counted with the observables. Added:

| Limit | Identifier | Value |
|---|---|---|
| Parametric claims recorded in one run | `registry-entries` | 256 |
| Estimated residence of the accepted parents of one run | `registry-residence` | 64 MiB |

Substituted values obey the input coefficient limit; powers and products
formed during instantiation obey the intermediate coefficient limit and are
charged to the instance and to its document. All values are provisional.

### Producer

`core.parametric_map_invariance`: `make-map-invariance-family`,
`map-invariance-family-certificate`, `certify-map-invariance-instance`,
`map-invariance-instance-subject-id`, `parametric-map-invariance-subject-id`.

## Limitations

- The variable limit (16, parameters included) admits the reciprocal column
  scaling of a 2 × 2 product with two columns (4 parameters, 8 variables)
  and not with three (6 and 12). The limit was not changed here.
- An instance states its whole proposition, so its size is that of a direct
  claim's inputs plus the reference and the substitution. It saves the
  checker's expansion, not the bytes of the proposition.
- A parent is checked again in every run that uses it. A persistent
  registry would have to state who may write it, how an entry is
  authenticated, and that an entry is void when the checker, its
  trusted-base statement or a schema version changes. None is specified.
- Assumptions are equalities in the parameters. Conditions on the variables
  (invariance on a variety) are not expressible.
- Rational parameter values only; a reciprocal is a second parameter with
  the assumption a·b − 1, never a division.
- Accepted claims are not composed: the composite of two certified maps is
  certified only by a claim about the expanded composite.

## Compatibility

- Existing kinds: verdicts unchanged.
- `eshkol_certcheck.check_claim` takes an optional third argument, the
  registry. Without it no instance has a parent.
- The certificate gate has 38 entries (was 33).
