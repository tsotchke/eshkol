---
kind: explanation
status: current
owner-area: stdlib
since: v1.4.0-connection
sources:
  - lib/core/ideal_invariance.esk
  - lib/core/ring.esk
  - lib/core/exact_linalg.esk
  - lib/core/certificate.esk
  - tools/certcheck/eshkol_certcheck.py
  - tests/stdlib/ideal_invariance_test.esk
  - tests/certificates/run_ideal_invariance_roundtrip.py
  - tests/certificates/run_ideal_invariance_corpus.py
  - tests/certificates/run_ideal_invariance_qualification.py
  - tests/certificates/run_ideal_invariance_stress.py
  - tests/certificates/requirements-qualification.txt
---
# ADR-0066: Ideal-invariance certificates, subject identity and inconclusive verdicts

**Status:** Proposed (2026-12-08)
**Date:** 2026-12-08
**Scope:** one new certificate kind, `ideal_invariance`; the identity of the
proposition a certificate is about, apart from the identity of the
certificate; admission against an expected proposition; a verdict for a
check that stopped at a stated resource limit; and the resource limits of
this kind.
**Depends on:** ADR-0047 (certificates and the independent checker),
ADR-0034 (exact computation over ring carriers), `core.ring`,
`core.exact_linalg`, `core.certificate`.

## Context

ADR-0047 gives every certified quantity a claim, a witness and a checker
that does not trust the producer. Three things it does not provide became
necessary when a certificate is used to authorize a transformation of a
program rather than to record a computed value.

1. **A structural claim.** That a polynomial vector field keeps a polynomial
   ideal invariant is a statement about a constraint system and a
   derivation, with a short witness (cofactors) and a check that is exact
   polynomial arithmetic. `polynomial_identity` can state each identity, but
   only with the Lie derivative already expanded by the producer. The
   checker then confirms that two expressions are equal and cannot tell that
   the left one is the derivative of the stated generator along the stated
   field.
2. **The proposition as an object.** A claim's `id` covers its label and
   witness. Two certificates of the same proposition with different
   cofactors have different ids, and a certificate of a different
   proposition is as acceptable to the checker as the intended one. A
   consumer that asks "is *this* constraint system invariant under *this*
   field" has nothing to compare against.
3. **A third outcome.** The checker accepts or rejects. A check that cannot
   finish within stated bounds is neither. Reporting it as a rejection says
   the mathematics is wrong when nothing was decided.

## Decision

### The claim

Over Q[x_1..x_n], for generators f_1..f_s, a field X = (X_1..X_n) and a
cofactor matrix C:

    X(f_i) = sum_k X_k * d f_i / d x_k = sum_j C_ij * f_j      for every i

| Part | Field | Content |
|---|---|---|
| inputs | `schema` | `"ideal_invariance.v1"` |
| inputs | `ring` | `{"coefficients":"Q","variables":[...]}`, ordered, distinct, non-empty |
| inputs | `generators` | s >= 1 polynomials, ordered |
| inputs | `field` | exactly n polynomials |
| output | | `{"t":"bool","v":true}` |
| witness | `cofactors` | s rows of s polynomials |

Keys appear in exactly this order and no other key is admitted. There are no
premises.

A polynomial is a **canonical term list**: `[{"e":[e_1..e_n],"c":C}, ...]`
in strictly decreasing lexicographic order of exponent lists, with `C`
either `{"t":"z","v":"<decimal>"}` or `{"t":"q","n":"<decimal>","d":"<decimal>"}`
in lowest terms with denominator above one. The zero polynomial is `[]`.
A zero coefficient, a repeated monomial, an unreduced fraction, a sign or
leading zero in a decimal, or a number that is not a string is rejected.
The checker never normalizes: one polynomial has one encoding, so the
hashes below identify mathematics and not presentation.

The checker computes every Lie derivative itself. The claim has no field for
it.

### Three identities

| Identity | Covers | Answers | Status |
|---|---|---|---|
| Subject id | `"sha256:" + sha256("eshkol.certificate.subject.v1:" + canonical({"kind","inputs"}))` | Which proposition | This record |
| Evidence id | the claim `id` of ADR-0047 (kind, label, inputs, output, witness, premises) | Which certificate | Unchanged |
| Realization id | nothing yet | Which executable artifact the proposition describes | Not defined |

The subject id includes the kind, the schema version, the ring with its
variable order, the generators and the field, under a domain-separation
prefix. It excludes the label and the cofactors: two different witnesses of
one proposition have one subject id and two evidence ids. The realization id
is named so that no reader takes a subject id to bind compiled code. Nothing
in this record ties a polynomial system to an executable.

### Truth, subject and admission are separate

| Question | Decided by |
|---|---|
| Is the claim true | the checker's arithmetic |
| Is it the claim that was asked for | `--expect-subject` |
| May the consumer act on it | the consumer; no checker output is an authorization |

`--expect-subject sha256:<64 lower-case hex>` applies to `ideal_invariance`
claims only. With it, an accepted claim about another subject is reported
`SUBJECT-MISMATCH` (`subject.mismatch`); the run fails unless at least one
accepted claim is about the expected subject (`subject.unestablished`).
A permuted variable list, a rescaled generator and a doubled field each give
a true claim, accepted without the option and refused with it.

### Verdicts, identifiers and exit status

| Verdict | Meaning | Exit status of a run containing it |
|---|---|---|
| `ACCEPTED` | the identities hold | 0 if every claim is accepted |
| `CONDITIONAL` | ADR-0047, unchanged | unchanged |
| `REJECTED` | the claim is not a valid certificate | 1 |
| `SUBJECT-MISMATCH` | true, about another proposition, or none established | 1 |
| `INCONCLUSIVE` | a stated limit was reached; nothing is asserted | 3 when nothing is rejected |

Usage errors keep exit status 2. A run with both a rejection and an
inconclusive claim exits 1.

Every non-accepting detail of this kind begins with a stable identifier:

| Class | Identifiers |
|---|---|
| Invalid | `invalid.noncanonical`, `invalid.shape`, `invalid.output`, `invalid.identity-remainder`, `invalid.malformed` |
| Unsupported | `unsupported.schema`, `unsupported.coefficient-ring`, `unsupported.number`, `unsupported.negative-exponent` |
| Resource | `resource.<limit>` for each limit below, `resource.checker-failure` |
| Subject | `subject.mismatch`, `subject.unestablished` |

Invalid mathematics, arithmetic outside the fragment, exhaustion and a
substituted subject are therefore distinguishable by a program.

### Resource limits (provisional version 1 profile)

| Limit | Value | Counted |
|---|---|---|
| `claim-bytes` | 4 MiB | canonical encoding of the claim |
| `variables` | 16 | |
| `generators` | 32 | |
| `input-terms` | 4096 | per input polynomial |
| `input-exponent` | 64 | per variable |
| `input-coefficient-bits` | 4096 | numerator and denominator, each |
| `intermediate-terms` | 65536 | in the accumulator |
| `intermediate-coefficient-bits` | 16384 | numerator and denominator, each |
| `term-products` | 2^22 | per claim |
| `work` | 2^34 units | per claim |
| `residence` | 64 MiB, estimated | per claim |

**Work** is a deterministic counter, charged before each operation from the
lengths of its operands. It charges: the decimal conversion of every input
integer; the lowest-terms test of every input fraction; every input term;
every term visited by differentiation, including those that vanish; every
operand table; and every product together with its accumulation and
renormalization, as `16 + n + la*lb/64 + (la + lb + lo)^2/4096` for operand
lengths `la`, `lb` and existing accumulator length `lo` in bits. A product
whose result is small is charged for its operands. A decimal string longer
than a 4096-bit integer can be is refused by its length, before conversion.

**Residence** is an estimate of the bytes held in the checker's polynomial
values: the inputs, one derivative, the accumulator and operand tables. It
is not the memory of the process. The process also holds the parsed
document, the interpreter and transient big integers.

**Document limits** apply to every document, whatever kinds it holds:

| Limit | Value | Counted |
|---|---|---|
| `document-bytes` | 64 MiB | file size, tested before the file is read |
| `document-claims` | 4096 | claims in one document |
| `document-work` | 2^36 units | work of all `ideal_invariance` claims of the document |
| `document-term-products` | 2^25 | term products of all `ideal_invariance` claims of the document |
| `json-integer-digits` | 4300 | decimal digits of one JSON integer literal |

A document beyond one of them is `INCONCLUSIVE` with the identifier
`resource.<limit>`. Aggregate counters start afresh for each document. After
an aggregate limit is reached, every later `ideal_invariance` claim of that
document is inconclusive. Malformed JSON (truncated text, a duplicate key,
a non-finite constant) is `REJECTED` as an unreadable document. An integer
literal longer than `json-integer-digits` is valid JSON beyond a limit, so
it is `INCONCLUSIVE`; the interpreter's own refusal to convert very long
decimal strings is left in force, and the length is tested before it.

**Process containment** is separate: `--memory-limit-mib N` caps the address
space of the checker process, and exhaustion is `INCONCLUSIVE`
(`resource.checker-failure`, exit status 3).

The limit table is a specification of when the checker stops. It is not a
guarantee of execution time or memory. See "Measured behaviour" and
"Limitations".

### Producer

`core.ideal_invariance` provides `certify-ideal-invariance`,
`discover-invariance-cofactors` and `ideal-invariance-subject-id`. All
polynomial arithmetic is `core.ring`; discovery is one
`exact-affine-solve` of `core.exact_linalg` per generator; sealing and
documents are `core.certificate`. There is no second polynomial
implementation. A certificate is returned only after the module has checked
the remainder itself; discovery returns `degree-bound-exhausted` when no
cofactors exist within the bound.

### Backward compatibility

- Claims of the fourteen existing kinds take the same code path as before.
  Their output and exit status are byte-identical under the old and new
  checker on every committed fixture, with and without `--strict`.
- Exit status 3 and the verdict `INCONCLUSIVE` can arise only from an
  `ideal_invariance` claim or from memory exhaustion of the process.
- `--expect-subject` and `--memory-limit-mib` are new options; absent, the
  behaviour is unchanged.
- Three behaviours change for documents of any kind, all outside the range
  of the committed fixtures: a document above 64 MiB or with more than 4096
  claims is `INCONCLUSIVE` (exit status 3) instead of being checked; a
  document with an integer literal above 4300 digits is `INCONCLUSIVE`
  instead of rejected as unreadable; a document nested too deeply for the
  interpreter is `INCONCLUSIVE` instead of an uncaught error.
- The trusted-base statement gains one entry, the Leibniz rule for
  derivations of a polynomial ring.
- The tamper suite and the Lean export are unchanged. No `ideal_invariance`
  fixture is placed in `tests/certificates/fixtures`, so both keep their
  inputs.

## Options considered

| Option | Rejected because |
|---|---|
| State each identity as `polynomial_identity` | the producer expands the derivative; the claim does not bind field and generators |
| Expression trees as the polynomial encoding | one polynomial has many trees; the subject id would identify presentation |
| Put the cofactors in the subject | two valid witnesses of one proposition would be two propositions |
| Report exhaustion as `REJECTED` | asserts that the mathematics is invalid when nothing was decided |
| A limit on term products only | does not bound rational accumulation, lowest-terms tests, differentiation or reading |
| Other coefficient rings, Lean export | excluded from version 1 to keep the checker small |

## What the claim does not establish

Existence of the flow of X; invariance of a real variety where the flow
does not exist; preservation by any finite step of an integrator or
optimizer; that the ideal is radical or prime; uniqueness of the cofactors;
anything about another generating set, variable order or coefficient ring;
that any executable computes X. Preservation by a finite polynomial map is a
different claim kind with its own specification.

## Measured behaviour

One run of `run_ideal_invariance_stress.py`, 2026-12-08, CPython 3.14 on a
loaded x86-64 host. Wall time is that of the whole checker process, of
which about 0.04 s is interpreter start. Every case was run a second time
under `--memory-limit-mib 512` and gave the same verdict and exit status.

| Family | Case | Verdict | Term products | Work units | Estimated residence | Wall | Peak resident set |
|---|---|---|---|---|---|---|---|
| Long integers | 2 x 4096 products, 4096-bit | accepted | 8,192 | 2.49e9 | 4.7 MiB | 0.13 s | 28 MiB |
| Transient | 2 x 4096 products of 4000-bit rationals, each product 1 | accepted | 8,192 | 8.78e9 | 0.4 MiB | 0.13 s | 24 MiB |
| Coprime denominators | 8 x 8, 900-bit, sums of up to 8 | accepted | 128 | 6.1e6 | 0.03 MiB | 0.04 s | 22 MiB |
| Coprime denominators | 8 x 8, 2000-bit | `resource.intermediate-coefficient-bits` | | | | 0.04 s | 22 MiB |
| Accumulation | 2 x 2^20 products onto 3969 monomials, 512-bit denominator | accepted | 2,097,152 | 1.11e10 | 1.9 MiB | 6.2 s | 30 MiB |
| Cancellation | 65536 terms, 1024-bit, all cancelled | accepted | 131,072 | 2.49e9 | 24.8 MiB | 0.39 s | 54 MiB |
| Expansion | 65536 terms, small coefficients | accepted | 131,072 | 2.9e6 | 8.8 MiB | 0.23 s | 36 MiB |
| Expansion | 65536 retained 3800-bit rationals | `resource.residence` | | | | 1.2 s | 99 MiB |
| Mid length | 2^22 products, 16-bit | accepted | 4,194,304 | 1.5e8 | 1.7 MiB | 8.1 s | 28 MiB |
| Mid length | 2^22 products, 64-bit | accepted | 4,194,304 | 1.40e9 | 1.9 MiB | 11.4 s | 29 MiB |
| Mid length | 2^22 products, 128-bit | accepted | 4,194,304 | 5.44e9 | 2.2 MiB | 14.5 s | 30 MiB |
| Mid length | 2^22 products, 180-bit | accepted | 4,194,304 | 1.07e10 | 2.4 MiB | 16.9 s | 31 MiB |
| Mid length | 2^22 products, 256-bit | `resource.work` | | | | 16.7 s | 31 MiB |
| Mid length | 2^22 products, distinct 48-bit denominators | `resource.intermediate-coefficient-bits` | | | | 1.4 s | 36 MiB |
| Refusal | 2 x 65536 products of 8192-bit rationals | `resource.work` | | | | 1.1 s | 61 MiB |
| Refusal | one coefficient of 1,000,000 digits | `resource.input-coefficient-bits` | | | | 0.10 s | 25 MiB |
| Refusal | a claim of 16 MiB | `resource.claim-bytes` | | | | 1.1 s | 86 MiB |

Observed in this sample: the longest accepted check took 16.9 s, at 62 % of
the work limit and exactly at the term-product limit; no case exceeded
99 MiB resident; every refusal was deterministic and arrived within 17 s.
The resident set is the interpreter (about 22 MiB) plus the parsed document
plus between 1.2 and 1.6 times the estimated residence. Under a 96 MiB
address-space cap the residence case ends `INCONCLUSIVE` with exit status 3
(qualification suite, section "status").

Qualification on the same host: 314 of 314 cases; 179 corpus claims decided
by sympy 1.14.0 (62 true, 117 false); 22 deliberately wrong checkers, 22
convicted by the suite. The stress campaign was run before the document
limits were added; they do not alter the per-claim figures above.

## Limitations

- The worst admissible claim under the limit table has not been found; the
  stress campaign is a sample, not a search.
- The work counter is not proportional to time. It charges long operands
  quadratically, while the interpreter's big-integer arithmetic is faster
  than quadratic; and it charges short operands a constant that is smaller
  than the interpreter's per-operation overhead. Time per work unit
  therefore varies by about three orders of magnitude across the campaign.
  The term-product limit, not the work limit, bounds the short-operand
  regime.
- The aggregate work and term-product limits count `ideal_invariance`
  claims only. Claims of the fourteen earlier kinds have no work counter; a
  document of them is bounded by its size and claim count alone.
- Limits are per document. A run over many documents is not bounded.
- `--memory-limit-mib` uses `RLIMIT_AS` and is available on POSIX hosts only.
- The producer inherits the 64-bit numerator and denominator bound of
  Eshkol's rationals (ADR-0047); the checker is exact at any length within
  its limits.
- The sympy oracle is a qualification-only requirement, pinned in
  `tests/certificates/requirements-qualification.txt` (sympy 1.14.0, mpmath
  1.3.0). Neither the checker nor the producer imports it. With sympy absent
  or of another version the qualification entry is reported as skipped. It
  is therefore not an entry of `scripts/run_certificate_gate.sh`, which
  counts a test that did not pass as a failure; the gate holds the five
  entries that need only the build and python3.
- `since` in this record's front matter is the release tag the build tree
  itself reports (`build/release-tag`), not a statement about the release in
  which the change will ship.

## Evidence

- `tests/stdlib/ideal_invariance_test.esk` (`ideal_invariance_jit`,
  `ideal_invariance_aot`): the producer's operations and failure modes, one
  requirement per test name.
- `tests/certificates/run_ideal_invariance_roundtrip.py`
  (`ideal_invariance_roundtrip_jit`, `_aot`): produce, check, recompute the
  subject identifiers, admit under the expected subject, refuse substituted
  and altered claims.
- `tests/certificates/ideal_invariance/corpus.json` with
  `run_ideal_invariance_corpus.py` (`ideal_invariance_corpus`): the stored
  cases whose verdicts sympy decided, replayed with the standard library.
- `tests/certificates/run_ideal_invariance_qualification.py`
  (`ideal_invariance_qualification`, skipped without sympy): the corpus
  decided again, canonical-form and fragment cases, accounting against
  values computed by hand, document limits and the classification of
  unreadable input, subject binding, exit statuses, each limit at the
  boundary and one past it.
- `tests/certificates/run_ideal_invariance_stress.py`: the resource
  campaign; not registered with ctest.

## Staging

| Stage | Content | Gate |
|---|---|---|
| This record | the kind, subject id, expected-subject admission, `INCONCLUSIVE`, the provisional limit profile | the six `ideal_invariance_*` tests and the unchanged `certificate_*` tests |
| Later, separate records | finite-map preservation; value preservation; rational maps with denominator and domain obligations; a realization id | their own specifications |
