---
kind: reference
status: current
owner-area: stdlib
since: v1.7.0-synthesis
sources:
  - lib/core/certificate.esk
  - lib/core/transcript.esk
  - lib/core/ideal_invariance.esk
  - lib/core/polynomial_map_invariance.esk
  - lib/core/parametric_map_invariance.esk
  - lib/core/map_invariance_composition.esk
  - tools/certcheck/eshkol_certcheck.py
  - tools/certcheck/lean_export.py
  - tools/certcheck/tamper_suite.py
  - tests/stdlib/certificate_test.esk
  - tests/certificates/run_certificate_roundtrip.py
---

# `core.certificate` — certificates checked outside Eshkol

`(require core.certificate)` turns a certified result into a
**certificate**: the result, its exact inputs, and a **witness** that lets a
small program that does not trust the compiler confirm the result by cheap
recomputation. The checker is `tools/certcheck/eshkol_certcheck.py`; the
decidable finite facts also export to Lean 4. Design record:
[ADR-0047](../../design/adr/0047-certificates-and-independent-checker.md).

```scheme
(require core.certificate)
(define c (certify-smith-normal-form (vector (vector 2 4 4) (vector -6 6 12) (vector 10 -4 -16))))
(certificate-value c)        ;; => ((2 6 12) U V), as smith-normal-form returns
(certificate-kind c)         ;; => "smith_normal_form"
(certificate-id c)           ;; => "sha256:..."
(certificate-write-file "snf.json" "my-program" (list c))
```

```text
python3 tools/certcheck/eshkol_certcheck.py snf.json
snf.json: program='my-program' claims=1
  ACCEPTED kind=smith_normal_form label='smith_normal_form': invariant factors [2, 6, 12]
RESULT: ALL ACCEPTED
```

## Kinds

| Producer | Kind | Witness | The checker confirms |
|---|---|---|---|
| `(certify-rank A)` | `rank` (over Q) | independent rows and pivot columns; a kernel basis and its free columns | the named minor is nonsingular; A k = 0 for each kernel vector; the kernel vectors are independent |
| `(certify-determinant A)` | `determinant` | `perm`, `L`, `U` from `exact-plu` | P A = L U, L unit lower, U upper; det = sign(P) * prod diag U |
| `(certify-smith-normal-form A)` | `smith_normal_form` (integer A) | `U`, `V`, `U_inv`, `V_inv` | U A V = D; U U^-1 = I; V V^-1 = I; d_1 \| d_2 \| ... |
| `(certify-linear-solution A b)` | `linear_solution` | `inverse` | A A^-1 = I; A x = b |
| `(certify-solve-enclosure A b x R [w dA db])` | `linear_solve_enclosure` | the norm (weighted max) | recomputes residual, I - R A, theta < 1 and the radii of `core.certified_solve`; each box contains x +- radius |
| `(certify-psd M)` | `psd` | `B`, `D` with D > 0, or `v` | M = B^T diag(D) B, or v^T M v < 0 |
| `(certify-integer-gcd a b)` | `integer_gcd` | `s`, `t`, `a_over_g`, `b_over_g` | s a + t b = g; g divides a and b |
| `(certify-poly-gcd a b)` | `poly_gcd` (Q[x], monic) | `s`, `t`, cofactors | the same identities in Q[x] |
| `(certify-polynomial-identity lhs rhs)` | `polynomial_identity` | variables and the normal form of lhs - rhs | its own expansion of both sides equals the stated difference; the output is whether it is empty |
| `(certify-primality n)` | `primality` | a Pratt tree; or a Miller-Rabin base, a factor, or n < 2 | the Pratt conditions at every node; the base fails Miller-Rabin; the factor divides |
| `(certify-polynomial-range coeffs lo hi)` | `polynomial_range` | the centre and the re-expanded coefficients | p(x) = sum q_i (x - c)^i; the range contains q_0 +- sum \|q_i\| r^i |
| `(certify-taylor-model-range tm)` | `taylor_model_range` | rounding `outward`, the order | the range contains P([-r, r]) + R in exact arithmetic; CONDITIONAL on the premise `remainder_bound` |
| `(certify-cocycle D z)` | `cocycle` | the product D z | D z, and whether it is zero |
| `(certify-cohomology-class D z)` | `cohomology_class` (over Z) | `w` with D w = z; or a Smith form of D and an index | D w = z; or U D V = diag(d), U, V invertible over Z and (U z)_i not in d_i Z |

Each producer takes an optional label as its last argument. Every value in
a witness must be exact: a value that has left the exact tower raises
instead of being recorded. Doubles (Taylor coefficients, interval
endpoints) are recorded exactly with `tv-float` as m * 2^e.

`pratt-certificate p` returns the Pratt tree of a prime on its own.

## Claim and document format

A claim is the ordered JSON object
`{"kind","label","inputs","output","witness","premises","id","hash"}`:
a [`core.transcript`](transcript.md) claim with the witness, the premises
the checker takes on trust (empty for every kind but
`taylor_model_range`), the sha256 content address `id`, and the
`core.transcript` fnv1a-64 `hash`. A document is
`{"schema":"eshkol.certificate.v1","program":...,"claims":[...]}`.
`scripts/math_crosscheck/replay_check.py` reads certificate documents too
and replays the kinds it knows.

The identifiers name a claim; they do not prove it. The checker rejects a
claim whose `id` or `hash` does not match, and accepts one only when the
mathematics checks.

## Sinks and the `(certify ...)` form

| Procedure | Meaning |
|---|---|
| `(certificate-open program)` | a sink, active iff `ESHKOL_CERTIFICATES` names a file |
| `(certificate-open-path program path)` | an active sink bound to `path` |
| `(certificate-record! h c)` / `(certificate-close! h)` | add a claim / write the document (the sink stays usable) |
| `(certificate-write-file path program list)` | write a list of certificates in one step |
| `(certificate->json c)` | the sealed claim as JSON text |
| `(make-certificate kind label inputs output witness premises value)` | build a certificate for a new kind |

```scheme
(require core.certificate)
(define d (certify (exact-det M)))      ;; d is (exact-det M)
```

`(certify (f arg ...))` evaluates to `(f arg ...)`. When
`ESHKOL_CERTIFICATES` is set it also appends a certificate for the call to
that file (the program name comes from `ESHKOL_CERTIFICATES_PROGRAM`). The
compiler rewrites the form to `(certify-call "f" f (list arg ...))` on the
native and VM paths. Registered names: `exact-rank`, `exact-det`,
`smith-normal-form`, `exact-solve`, `certify-linear-solve`,
`exact-psd-factor`, `gcd`, `exact-gcdext`, `exact-poly-gcdext`,
`exact-prime?`, `tm-range`; `(register-certifier! name producer)` adds one,
`(certifier-names)` lists them. `certify` is a reserved form name.

```text
ESHKOL_CERTIFICATES=out.json eshkol-run -r program.esk
python3 tools/certcheck/eshkol_certcheck.py out.json
```

## The checker and its trusted base

`tools/certcheck/eshkol_certcheck.py` uses the Python standard library and imports no Eshkol code.
`--trusted-base` prints what it relies on: the interpreter, the standard library,
the file, and one named theorem per kind. It runs no elimination,
factorization or search. Exit status 0 means the document passed the selected policy. With `--strict`,
conditional claims count as failures.

`tools/certcheck/tamper_suite.py` is the test of the checker: for every
claim it builds an unsealed edit, a resealed false output and a resealed
tampered witness, and requires each to be rejected.

## Lean export

```text
python3 tools/certcheck/lean_export.py out.json -o Out.lean
lean Out.lean
```

`determinant` (n <= 6), `rank` (integral matrices), `smith_normal_form`,
`integer_gcd`, `primality`, `cocycle` and `cohomology_class` claims become
Lean 4 theorems whose statement is the witness identity and whose proof is
`by decide`. The file depends on Lean core only. For a gcd it also proves,
through the lemma `bezout_gcd`, that every common divisor divides g. That a
Pratt tree implies primality (Lehmer's theorem, Mathlib's
`lucas_primality`) and rank-nullity are named in the file, not re-proved.
`tests/certificates/lean/` holds the files exported from the committed
fixtures; [CERTIFICATE_LEAN_CHECK.md](../../reports/CERTIFICATE_LEAN_CHECK.md)
records the Lean version that checked them.

## Reading invariance certificates

The [design note](../../design/certificate-evidence.md) explains how a
consumer can identify a proposition independently of the evidence for it.
The checker recomputes identities over the rationals. A subject match by
itself does not validate the witness or authorize a program transformation.

Supply `--expect-subject sha256:<64 lowercase hex digits>` from the intended
inputs. An unrelated subject or a missing required result fails the check.
Exit status 1 covers rejected claims and subject mismatches, 2 signals a
usage error, and 3 reports an inconclusive check when nothing was rejected.
The prefixes `invalid.`, `unsupported.`, `resource.` and `subject.` distinguish
the causes. Exhausting a budget leaves the identity undecided.

A polynomial is a **canonical term list**: `[{"e":[e_1..e_n],"c":C}, ...]`
in strictly decreasing lexicographic order of exponent lists, with `C`
either `{"t":"z","v":"<decimal>"}` or `{"t":"q","n":"<decimal>","d":"<decimal>"}`
in lowest terms with denominator above one. The zero polynomial is `[]`.
The checker refuses noncanonical input, including a repeated monomial,
zero coefficient or unreduced fraction. Use the specified variable order.

## Ideal invariance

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

Load `core.ideal_invariance` to certify that a polynomial vector field
preserves the ideal generated by a list of polynomials. Row i of the
cofactor matrix expresses the derivative of generator i along the field
as a linear combination of the generators. For rotation the derivative
of the circle equation is zero, so a single zero cofactor suffices.

```scheme
(require core.ideal_invariance)
(require core.certificate)
(define circle '(- (+ (expt x 2) (expt y 2)) 1))
(define proof (certify-ideal-invariance '(x y) '((- y) x)
                (list circle) '((0)) "circle-rotation"))
(display (certificate-value proof))
```

Use `discover-invariance-cofactors` to search up to a chosen degree.
The independent checker verifies the supplied identity directly.
Pass `--expect-subject sha256:HEX` with an independently obtained subject
identifier to bind the result to the intended inputs. The optional
`--memory-limit-mib N` limits process address space on supported systems.
An inconclusive result does not establish invariance.

### Ideal certificate limits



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

## Polynomial maps

```
kind     polynomial_map_invariance
inputs   schema       "polynomial_map_invariance.v1"
         ring         {coefficients: "Q", variables: [names]}
         observables  [g_1 .. g_m]   canonical term lists, m >= 1, order significant
         map          [T_1 .. T_n]   canonical term lists; T_k is the image of variable k
output   the constant true
witness  {}
```

The checker requires an empty witness and performs substitution itself.
The product of observable degree and map degree is limited to 64.
A variable in a denominator falls outside this polynomial fragment.

For a discrete map T, `certify-polynomial-map-invariance` checks the
polynomial identity g(T(x)) = g(x) for each observable g. Supply one
image per variable in the declared order. This rational rotation
preserves the squared radius.

```scheme
(require core.polynomial_map_invariance)
(require core.certificate)
(define radius2 '(+ (expt x 2) (expt y 2)))
(define rotation '((- (* 3/5 x) (* 4/5 y)) (+ (* 4/5 x) (* 3/5 y))))
(display (certificate-value
  (certify-polynomial-map-invariance '(x y) rotation (list radius2) "rotation")))
```

The producer uses `core.canonical_polynomial` to encode exact terms.
Use `polynomial-map-invariance-subject-id` to identify the proposition.

## Parametric families and instances

A family supplies polynomial assumptions on parameters and a cofactor
row per observable. For a rotation, the change in squared radius equals
the squared radius times c² + s² − 1.

```scheme
(require core.parametric_map_invariance)
(require core.polynomial_map_invariance)
(require core.certificate)
(define radius2 '(+ (expt x 2) (expt y 2)))
(define rotations
  (make-map-invariance-family '(c s) '(x y)
    '((- (+ (expt c 2) (expt s 2)) 1)) (list radius2)
    '((- (* c x) (* s y)) (+ (* s x) (* c y)))
    (list (list radius2)) "rotation"))
(display (certificate-value (map-invariance-family-certificate rotations)))
```

### Family and instance encodings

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


### Compact form

```text
kind     polynomial_map_invariance_compact_instance
inputs   schema       "polynomial_map_invariance_compact_instance.v1"
output   the constant true
witness  parent       {evidence, subject, schema}     as in the expanded form
         substitution one exact rational per parent parameter
```

Use `certify-map-invariance-instance` for the expanded form or
`certify-compact-map-invariance-instance` for the compact form. The compact
form omits the proposition. The checker validates the derived inputs under
the same limits as a direct map claim.

Present the parent before an instance. The checker verifies each rational
substitution against the assumptions. An expanded instance states the map
for comparison. A compact instance lets the checker derive it. Both identify
the same proposition. Under `--expect-subject`, a family qualifies only as
a dependency of an admitted claim. An unrelated parent fails the check.

## Composing evidence

```text
kind     polynomial_map_invariance_composition
inputs   schema       "polynomial_map_invariance_composition.v1"
         proposition  the inputs object of a polynomial_map_invariance.v1
                      claim about the composite map W
output   the constant true
witness  first        {evidence, subject}   the map applied first  (T)
         second       {evidence, subject}   the map applied second (U)
```

The checker resolves both concrete premises and verifies the variable and
observable order. It computes U(T(x)) and compares each component with W.
A family needs a concrete instance before it can serve as a premise.
Dependency depth is limited to 16. A missing premise yields
`dependency.missing`, a rejected one yields `dependency.rejected` and
a stopped one yields `dependency.inconclusive` or an inconclusive verdict.

Keep the premises and their dependents in one document, in dependency
order. A later document cannot reuse an earlier document's evidence.
For compatible maps with the same observables, supply the evidence for
the first map followed by the evidence for the second.

```scheme
(require core.map_invariance_composition)
(require core.parametric_map_invariance)
(require core.polynomial_map_invariance)
(require core.certificate)
(define obs '((+ (expt x 2) (expt y 2))))
(define a (direct-map-invariance-evidence '(x y) '((- y) x) obs "A"))
(define b (direct-map-invariance-evidence '(x y) '(x (- y)) obs "B"))
(define ba (compose-map-invariance-evidence a b "B-after-A"))
(display (certificate-value (map-invariance-evidence-certificate ba)))
```

Direct and composed proofs of the same map can share a subject identifier
while retaining distinct evidence identifiers.

## Reporting checker work

```sh
python3 tools/certcheck/eshkol_certcheck.py --report-work --dir tests/certificates/fixtures
```

The option prints per-claim counters, including work spent on refused
and stopped claims, followed by document totals. Use these counters to
inspect term products and estimated residence. They do not measure peak
process memory. The default output is unchanged.

The claim line gives `claim_work`, `claim_term_products` and the running
`document_work`. The final line also gives `document_term_products`,
`largest_claim_residence` and `largest_record_residence`. Parsing and
hash verification are outside the arithmetic counters. See the
[stress measurements](../../../tests/certificates/resource-measurements.md)
for the relationship between these estimates and process memory.

## Tests

```text
ctest --test-dir build -R '^certificate_'
python3 tools/certcheck/eshkol_certcheck.py --dir tests/certificates/fixtures
python3 tools/certcheck/tamper_suite.py --dir tests/certificates/fixtures
./scripts/run_certificate_gate.sh
```
