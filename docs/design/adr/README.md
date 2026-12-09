---
kind: explanation
status: current
owner-area: docs
since: v1.3.5
sources:
  - docs/design/adr
  - .icc/adrs
  - ROADMAP.md
  - CHANGELOG.md
---
# Architecture Decision Records

An Architecture Decision Record (ADR) states one architectural decision: the
context that forces it, the decision itself, the alternatives rejected, and
the staged path that delivers it. A record is a blueprint. Its body is not
edited down when the tree lags behind it; the `Status:` line says how much of
the decision the tree carries, and the remaining stages stay in the record as
planned work. The release schedule for those stages is in
[`ROADMAP.md`](../../../ROADMAP.md).

This page is the index of every record in `docs/design/adr/`. The
documentation hub lists the same records in
[`docs/README.md`](../../README.md).

## Index

| Id | Title | Status | Date | Implemented in |
|---|---|---|---|---|
| [0000](0000-unified-trajectory.md) | Unified architectural trajectory | Accepted — partially implemented | 2026-07-09 | Stages 1 and 2: `inc/eshkol/frontend/node_identity.h` (`NodeId`), `inc/eshkol/frontend/semantic_identity.h` (`BindingId`, `NominalTypeId`, `TypeRef`), gates `scripts/run_adr0000_stage1_gate.sh` and `scripts/run_adr0000_stage2_gate.sh`; Stage 5 slice: `lib/core/dbsp.esk` |
| [0001](0001-oalr-concurrent-resident.md) | Concurrent, resident-grade OALR | Accepted — partially implemented | 2026-07-09 | Phase A accessor: `eshkol_memctx_current`, `eshkol_current_arena` in `lib/core/runtime_regions.cpp`; Phase C header definition: `eshkol_object_header_v2_t` in `inc/eshkol/memory_abi_v2.h` behind `ESHKOL_MEMORY_ABI_V2` |
| [0002](0002-ad-staged-dense-kernels.md) | Dense tensor AD nodes and a staged value-and-grad kernel | Accepted — partially implemented | 2026-07-09 | Phase A: `eshkol_value_and_grad` in `lib/core/runtime_autodiff.cpp`; Phase C dense nodes: `recordADNodeTensor` in `lib/backend/autodiff_codegen.cpp`, gate `scripts/run_dense_tensor_ad_gate.sh` |
| [0003](0003-codegen-vm-parity.md) | VM/LLVM parity conformance matrix and modularization notes | Superseded by `tests/vm_parity/PARITY.tsv` (op-by-op table) | 2026-07-09 | The live matrix is `tests/vm_parity/PARITY.tsv`, checked by `scripts/run_vm_parity.sh`; see [`docs/VM_PARITY.md`](../../VM_PARITY.md) |
| [0004](0004-type-system-trajectory.md) | One quantitative dependent type system for Eshkol | Accepted — partially implemented | 2026-07-09 | Type identity substrate: `inc/eshkol/frontend/semantic_identity.h`; the gradual relation of ADR 0013: `lib/types/type_relation.cpp` |
| [0005](0005-lambda-foundations-programs-to-weights.md) | Lambda foundations to resident programs-as-weights | Proposed | 2026-07-09 | — |
| [0006](0006-language-conformance-modules.md) | Binding-resolved libraries and proper tail invocation | Accepted — partially implemented | 2026-07-09 | `BindingId`, `ImportSet`, `ImportResolver`, `BindingResolver` in `inc/eshkol/frontend/semantic_identity.h` |
| [0007](0007-performance-pgo-wpo.md) | PGO, whole-program optimization, and staged training throughput | Accepted — partially implemented | 2026-07-09 | Phase 0 slice: `scripts/run_codegen_optlevel_tests.sh`, `bench/pgo_corpus/` with `scripts/run_pgo_corpus_smoke.sh` |
| [0008](0008-dev-experience-tooling.md) | One semantic tooling core for Eshkol developer experience | Accepted — partially implemented | 2026-07-09 | `WorkspaceResolver` in `inc/eshkol/frontend/workspace.h`, Diagnostic v1 in `inc/eshkol/frontend/diagnostic.h`, `eshkol check` and `eshkol doc modules` in `exe/eshkol.cpp` |
| [0009](0009-incremental-dataflow-dbsp.md) | Native DBSP-style incremental dataflow and unified differentiation | Accepted — partially implemented | 2026-07-09 | `core.dbsp` in `lib/core/dbsp.esk`, gate `scripts/run_dbsp_gate.sh`; reference page [`dbsp.md`](../../reference/stdlib/dbsp.md) |
| [0010](0010-closed-loop-assurance.md) | Closed-loop assurance architecture | Accepted — partially implemented | 2026-07-24 | `release-readiness-gate` in `.github/workflows/release.yml`, `.github/workflows/adversarial-nightly.yml`, `scripts/language_coverage.py`, `tests/diagnostics/` |
| [0011](0011-guest-collector-adapter.md) | Hosted guest collectors over OALR regions | Proposed | 2026-08-25 | — (the design's falsifier harness is [`0011-gc-adapter-falsifier/`](0011-gc-adapter-falsifier/build-and-run.sh)) |
| [0012](0012-object-abi-staged-migration.md) | Object ABI: discrimination, enforcement, and the staged migration | Accepted — partially implemented | 2026-08-25 | Stages 0-2: `.icc/abi-header-baseline.json` ratchet, `inc/eshkol/abi_fingerprint.h` (link-time guard, `ESHKOL_OBJECT_ABI_CACHE_TAG`), the WASM geometry guard |
| [0013](0013-gradual-type-relation.md) | One gradual type relation | Accepted — implemented in v1.3.5-evolve | 2026-09-14 | `TypeRelation` in `inc/eshkol/types/type_relation.h` and `lib/types/type_relation.cpp` |
| [0014](0014-release-invariant-contracts.md) | Release invariant contracts are measured before grading | Accepted — implemented in v1.3.5-evolve | 2026-09-14 | `scripts/lib/release_invariant_probes.sh`, `scripts/run_release_invariant_probes.sh`, `tests/toolchain/test_release_invariant_contracts.py`, `tests/toolchain/wasm_flat_ad_import_test.py` |
| [0015](0015-static-callee-binding-identity.md) | Static callee binding identity | Accepted — implemented in v1.3.5-evolve | 2026-09-14 | `inc/eshkol/backend/static_callee_binding.h` |
| [0016](0016-ad-alt-architect.md) | Staged dense-tensor reverse-mode AD and `value_and_grad` | Proposed | 2026-07-09 | — (ADR 0000 section 5 schedules four of its artifacts into the staged kernel ABI of ADR 0002 and keeps its typed static reverse schedule as the v2.0 endpoint) |
| [0017](0017-stochastic-binary-lambda-calculus.md) | Stochastic Binary Lambda Calculus | Proposed | 2026-08-30 | — (first slice targets v1.4.0) |
| [0018](0018-signed-curvature-stereographic-geometry.md) | Signed-curvature stereographic geometry and the K = 0 execution contract | Accepted (maintainer ruling 2026-08-30) | 2026-08-30 | — (targets v1.4.0) |
| [0019](0019-evergreen-documentation-architecture.md) | Evergreen documentation architecture | Accepted — partially implemented | 2026-09-17 | The v1.3.5 stage named in the record; contributor guide [`docs/DOCUMENTATION.md`](../../DOCUMENTATION.md) |
| [0020](0020-container-slot-store-boundary.md) | One store boundary for every container slot (amended: the vector API promotes a numeric carrier) | Accepted — implemented (#701) | 2026-09-17 | v1.3.5 |
| [0021](0021-ast-string-owner.md) | One owner for AST string payloads, one spelling for recorded paths | Accepted — implemented in v1.3.5-evolve | 2026-09-18 | `inc/eshkol/frontend/ast_strings.h`, `inc/eshkol/frontend/source_paths.h`, gates `ast_strings_test`, `source_paths_test`, `scripts/check_ast_string_owner.py`, `scripts/check_artifact_paths.py` |
| [0022](0022-ad-value-boundaries.md) | One boundary for each place a value crosses a representation | Accepted — implemented (#706) | 2026-09-18 | v1.3.5 |
| [0024](0024-unspecified-value.md) | One unspecified value | Accepted — implemented (#709) | 2026-09-18 | v1.3.5 |
| [0026](0026-syntax-rules-one-engine-one-renaming-rule.md) | One `syntax-rules` engine and one renaming rule | Accepted — implemented (SW-192) | 2026-09-22 | v1.3.5 |
| [0027](0027-recursive-taylor-level-carrier.md) | Nested differentiation uses one recursive Taylor level carrier | Accepted — implemented on native JIT and AOT | 2026-09-22 | v1.3.5 |
| [0028](0028-one-number-syntax-recognizer.md) | One number-syntax recognizer for every reader | Accepted — implemented on native JIT, AOT and the bytecode VM | 2026-09-22 | v1.3.5 |
| [0030](0030-stackful-coroutines-for-fibers.md) | Fibers run on stackful coroutines with a per-context dynamic state | Accepted — implemented on native JIT and AOT; bytecode VM Planned for v1.4.1 | 2026-10-23 | `inc/eshkol/core/coroutine.h`, `lib/core/runtime_coroutines_hosted.cpp`, `lib/core/fibers.esk`, gate `scripts/run_fibers_gate.py` |
| [0031](0031-differentiable-optimization.md) | Differentiating through optimization is one tape pullback per rule | Accepted — implemented in v1.4.0-connection | 2026-10-23 | `core.ml.diffopt` in `lib/core/ml/diffopt.esk`, gate `tests/ml/diffopt_test.esk` (CTest `diffopt_runtime_smoke`, `diffopt_aot_smoke`) |
| [0032](0032-exact-forward-control-fine-tuning.md) | Exact-forward control fine-tuning of the constructed interpreter | Accepted — implemented for v1.4.0 | 2026-10-23 | `lib/core/sdnc_finetune.c`, `inc/eshkol/core/saturating_vjp.h`, `sdnc_backward_smoothed` in `lib/core/sdnc_core.h`, ctests `sdnc_control_finetune`, `sdnc_finetune_unit`, `sdnc_finetune_surface_jit` |
| [0033](0033-core-sheaf-finite-sites.md) | `core.sheaf`: one sheaf-theory facility on finite sites | Accepted — implemented in `core.sheaf` | 2026-10-24 | `lib/core/sheaf.esk`, `lib/core/sheaf/`, `lib/core/integer_linalg.esk`; suite `tests/stdlib/sheaf_test.esk`; reference [`sheaf.md`](../../reference/stdlib/sheaf.md) |
| [0034](0034-ring-carriers-functor-of-points.md) | Ring carriers: the functor-of-points evaluation model | Accepted | 2026-10-24 | — (evidence program [`mathematics_functor_of_points.esk`](../../../examples/mathematics_functor_of_points.esk); first stage targets v1.4.1) |
| [0035](0035-kripke-joyal-semantics.md) | Kripke-Joyal semantics for local truth | Accepted — library implemented in `core.topos` | 2026-10-24 | `lib/core/topos.esk`; suites `tests/stdlib/topos_test.esk`, `topos_corpus_test.esk`, `topos_corpus_sheaf_test.esk`, `topos_reductions_test.esk`, `topos_jtranslation_test.esk`, `topos_local_ring_test.esk`; reference [`topos.md`](../../reference/stdlib/topos.md) |
| [0036](0036-core-category-finite-categories.md) | `core.category`: finite category theory as the shared base layer | Proposed — implemented in `core.category` | 2026-10-29 | `lib/core/category.esk`, `lib/core/category/`; suites `tests/stdlib/category_test.esk`, `category_s62_test.esk`; reference [`category.md`](../../reference/stdlib/category.md) |
| [0037](0037-simplicial-and-homological-algebra.md) | `core.simplicial` and `core.homological`: the algebraic-topology substrate | Proposed — implemented in `core.simplicial`, `core.homological` | 2026-10-29 | `lib/core/simplicial.esk`, `lib/core/simplicial/`, `lib/core/homological.esk`, `lib/core/homological/`; suites `tests/stdlib/simplicial_test.esk`, `homological_test.esk`; reference [`simplicial.md`](../../reference/stdlib/simplicial.md), [`homological.md`](../../reference/stdlib/homological.md) |
| [0038](0038-effective-homology.md) | `core.effective`: effective homology, homotopy groups and hypercover descent | On hold — implemented in `core.effective` | 2026-10-30 | `lib/core/effective.esk`, `lib/core/effective/`; suites `tests/stdlib/effective_test.esk`, `effective_homotopy_test.esk`, `effective_hypercover_test.esk`, `effective_pi6_s3_test.esk`; reference [`effective.md`](../../reference/stdlib/effective.md) |
| [0039](0039-lawvere-theories.md) | Algebraic theories as data: Lawvere theories and their models | Accepted — library implemented in `core.theory` | 2026-10-29 | `lib/core/theory.esk`, `lib/core/theory/`; `core.ring`'s law check; suites `tests/stdlib/theory_test.esk`, `theory_topos_test.esk`; reference [`theory.md`](../../reference/stdlib/theory.md) |
| [0040](0040-groebner-bases.md) | Groebner bases on ring carriers | Proposed | 2026-10-29 | `core.groebner`, K[x1..xn] in `core.ring` ([groebner.md](../../reference/stdlib/groebner.md)) |
| [0041](0041-core-monoidal-string-diagrams-zx.md) | `core.monoidal`: monoidal categories, string diagrams and the ZX-calculus | Proposed — implemented in `core.monoidal` | 2026-10-29 | `lib/core/monoidal.esk`, `lib/core/monoidal/`; suites `tests/stdlib/monoidal_test.esk`, `zx_test.esk`, `tests/quantum/zx_moonlab_crosscheck_test.esk`; reference [`monoidal.md`](../../reference/stdlib/monoidal.md), [`zx.md`](../../reference/stdlib/zx.md) |
| [0042](0042-dependent-type-enforcement.md) | Dependent type enforcement — bidirectional checking over one core term language | Proposed — implemented for v1.9.0-types (stages 1-4) | 2026-10-30 | `inc/eshkol/types/type_term.h`, `lib/types/type_term.cpp`, `TypeChecker::resolveTerm`/`judgeTails` in `lib/types/type_checker.cpp`; CTest `type_term_test`, `typesystem_dependent_corpus`, `dependent_type_engine_parity_gate` |
| [0043](0043-hott-identity-types-univalence-hits.md) | Identity types, univalence and higher inductive types | Proposed — the cubical kernel, on native JIT, AOT and the bytecode VM | 2026-10-30 | v1.9.0 |
| [0045](0045-algebraic-effects-and-handlers.md) | Algebraic effects and handlers, with effect rows | Proposed — implemented on native JIT, AOT and the bytecode VM | 2026-10-30 | v1.9.0 |
| [0046](0046-structural-types-rows-rank-sessions.md) | Structural types: row polymorphism, arbitrary rank and session types | Proposed — implemented on native JIT, AOT and the bytecode VM checker | 2026-10-30 | v1.9.0 |
| [0047](0047-certificates-and-independent-checker.md) | Certificates, an independent checker and a Lean export | Proposed — implemented in `core.certificate` and `tools/certcheck` | 2026-10-30 | `lib/core/certificate.esk`, `tools/certcheck/`; suites `tests/stdlib/certificate_test.esk`, `tests/certificates/`; reference [`certificate.md`](../../reference/stdlib/certificate.md) |
| [0048](0048-quantum-register-types-and-circuit-compilation.md) | Quantum register types `qreg<n>`, quantum regions and circuit compilation | Proposed — implemented in the checker and `core.quantum` | 2026-10-30 | `lib/types/quantum_types.cpp`, `lib/core/quantum/`; corpus `tests/typesystem/qreg_*.esk`; suites `tests/stdlib/quantum_*_test.esk`, `qaoa_test.esk`; reference [`quantum.md`](../../reference/stdlib/quantum.md) |
| [0049](0049-neuro-symbolic-bridge.md) | The v1.5.0 neuro-symbolic bridge — Noesis for the cognition, Eshkol for the substrate | Proposed — substrate and gap items implemented; upstreaming planned | 2026-10-30 | `core.ml.recurrent`, `core.ml.gradient_estimators`, `core.ml.hnsw`, `core.ml.bpe`, `core.ml.sparse`; builtin `stop-gradient` |
| [0050](0050-rigorous-numerics.md) | Rigorous numerics: directed rounding by default, compact-set bounds, torus averaging, interval and Taylor-model element tensors | Accepted — implemented on native JIT, AOT and the bytecode VM (for root review) | 2026-10-30 | v1.5.0 |
| [0051](0051-reasoning.md) | `core.reasoning`: chaining, constraints and SAT, knowledge graphs | Proposed | 2026-10-30 | — (targets v1.6.0-reasoning; library `lib/core/reasoning/`, gate `scripts/run_reasoning_gate.sh`) |
| [0052](0052-program-synthesis.md) | Program synthesis, `??` synthesis holes and graph neural networks | Proposed — implemented on native JIT and AOT | 2026-10-30 | v1.7.0 |
| [0054](0054-effective-and-presented-categories.md) | Effective and finitely presented categories: infinite categories in `core.category` | Proposed — implemented in `core.category.effective`, `.presented`, `.standard`, `.effective_kan` | 2026-10-30 | `lib/core/category/effective.esk`, `presented.esk`, `standard.esk`, `effective_kan.esk`; suites `tests/stdlib/category_effective_test.esk`, `tests/nlab/nlab_category_effective_test.esk`; proofs `tests/formal/coq/StringRewriting.v`; reference [`category-effective.md`](../../reference/stdlib/category-effective.md) |
| [0055](0055-socket-resource-leases.md) | Sockets and TLS sessions as resource leases | Proposed — implemented on native JIT and AOT | 2026-11-08 | v1.4.0 |
| [0056](0056-linear-handle-typestate.md) | Linear handle typestate for the strict resource profile | Proposed | 2026-11-08 | `inc/eshkol/strict_resource_contracts.h`, the ownership checker in `exe/eshkol-run.cpp` (`--strict-resources`), borrow-scope cleanup frames in `lib/core/runtime_continuations.cpp`; corpus `tests/v1_4_resource_ownership/` |
| [0057](0057-nested-differentiation-in-every-mode.md) | Nested differentiation in every mode | Proposed | 2026-11-08 | `esh_taylor_t::epoch`, `eshkol_ad_nested_seed` in `lib/core/runtime_taylor.c`; `emitForwardColumnGradient`, `emitPassLiveAt` in `lib/backend/autodiff_codegen.cpp`; `eshkol_ad_linear_record` in `lib/core/runtime_autodiff.cpp`; gate `tests/ad/nested_depth_matrix_test.esk` |
| [0058](0058-exact-tensor-element-type.md) | The exact tensor element type: exact rationals in tensor storage, exact linear-algebra kernels, contagion by operand dtype | Proposed — implemented on native JIT and AOT; the bytecode VM refuses the dtype explicitly | 2026-11-08 | v1.4.0 |
| [0060](0060-program-entry-and-physical-names.md) | One program-entry rule and Eshkol-owned physical names (implements ADR-0006 section 5) | Proposed | 2026-09-26 | v1.4.0 |
| [0061](0061-eshkol-verificatum.md) | Eshkol Verificatum — Independent Proof Checking and Verified Refinement | Proposed | 2026-11-20 | Restricted R0 [proof replay](../../../verification/lean-kernel/replay.py) |
| [0062](0062-operator-algebras-sigma-cstar-cp-instruments.md) | Operator algebras, $\sigma C^*$-algebras, exact Choi–PSD $\sigma$CP-instruments, and noncommutative Giry semantics | Accepted — implemented in `core.operator` | 2026-11-25 | `lib/core/operator.esk`, `lib/core/operator/`; suite `tests/stdlib/operator_cstar_cp_test.esk` |
| [0063](0063-hodge-theory-algebraic-groups-integrable-systems.md) | Computable Hodge theory, diffeomorphic algebraic groups, and exact integrable systems | Accepted — implemented in `core.hodge`, `core.alg_group`, `core.integrable` | 2026-11-25 | `lib/core/hodge.esk`, `lib/core/alg_group.esk`, `lib/core/integrable.esk`; suites `hodge_cycles_periods_test.esk`, `alg_group_diffeo_git_test.esk`, `integrable_lax_hitchin_qybe_test.esk`, `hodge_hitchin_lean4_test.esk` |
| [0064](0064-architectural-vm-parity-unification.md) | Architectural VM Parity Unification (Zero-Gap Single-Source Runtime) | Accepted | 2026-11-26 | `scripts/check_wasm_size_budget.py`, 4-wave VM parity unification (`PARITY.tsv` 322 → 0 gaps) |
| [0065](0065-native-observation.md) | Native observation and execution evidence | Proposed | 2026-12-02 | — |
| [0066](0066-ideal-invariance-certificates.md) | Ideal-invariance certificates, subject identity and inconclusive verdicts | Proposed — implemented in `core.ideal_invariance` and `tools/certcheck` | 2026-12-08 | `lib/core/ideal_invariance.esk`, `tools/certcheck/eshkol_certcheck.py`; suites `tests/stdlib/ideal_invariance_test.esk`, `tests/certificates/run_ideal_invariance_*.py` |
| [0067](0067-polynomial-map-invariance-certificates.md) | Polynomial-map invariance certificates: an observable unchanged by a finite polynomial map | Proposed — implemented in `core.polynomial_map_invariance` and `tools/certcheck` | 2026-12-09 | `lib/core/polynomial_map_invariance.esk`, `lib/core/canonical_polynomial.esk`, `tools/certcheck/eshkol_certcheck.py`; suites `tests/stdlib/polynomial_map_invariance_test.esk`, `tests/certificates/run_polynomial_map_invariance_*.py` |
| [0068](0068-parametric-map-invariance-and-instances.md) | Parametric map invariance and certified instances: one subject by two forms of evidence; dependency outcomes | Proposed — implemented in `core.parametric_map_invariance` and `tools/certcheck` | 2026-12-09 | `lib/core/parametric_map_invariance.esk`, `tools/certcheck/eshkol_certcheck.py`; suites `tests/stdlib/parametric_map_invariance_test.esk`, `tests/certificates/run_parametric_map_invariance_*.py` |
| [0069](0069-compact-map-invariance-instances.md) | Compact map-invariance instances: parent reference and substitution, proposition and subject derived by the checker | Proposed — implemented in `core.parametric_map_invariance` and `tools/certcheck` | 2026-12-09 | `lib/core/parametric_map_invariance.esk`, `tools/certcheck/eshkol_certcheck.py`; suites as ADR-0068 |
| [0070](0070-map-invariance-composition.md) | Composition of map-invariance evidence: two accepted premises about the same observables, composite formed by the checker | Proposed — implemented in `core.map_invariance_composition` and `tools/certcheck` | 2026-12-09 | `lib/core/map_invariance_composition.esk`, `tools/certcheck/eshkol_certcheck.py`; `tests/certificates/run_map_invariance_composition_*.py` |
| [0071](0071-document-local-dependencies.md) | Dependencies are local to a document: a parent, like a premise, must be an accepted earlier claim of the same document | Proposed — implemented in `tools/certcheck` | 2026-12-09 | `tools/certcheck/eshkol_certcheck.py`; `tests/certificates/run_parametric_map_invariance_qualification.py` (section scope) |
| [0072](0072-work-report-for-refused-claims.md) | `--report-work`: counted work per claim and per document, refused and stopped claims included | Proposed — implemented in `tools/certcheck` | 2026-12-09 | `tools/certcheck/eshkol_certcheck.py`; `tests/certificates/run_map_invariance_composition_qualification.py` (section accounting) |
| [0073](0073-certificate-resource-boundary.md) | What work units, residence estimates, document limits and the address-space cap each bound; parsed-document memory | Proposed — documentation only | 2026-12-09 | `tools/certcheck/eshkol_certcheck.py`; `tests/certificates/run_map_invariance_stress.py` |

## Numbering

Each record has exactly one number, and each number names exactly one record.
A new record takes the next free number, which is one more than the highest
number in the index above. A number is never reused, including the number of a
superseded or withdrawn record: the old record stays in the directory with its
status changed, and the replacement gets a new number. The file name starts
with the four-digit number and a short slug (`0013-gradual-type-relation.md`),
and the H1 repeats the number (`# ADR-0013: One gradual type relation`). A
supporting directory carries the number of the record that owns it
(`0011-gc-adapter-falsifier/` belongs to ADR 0011).

Three records carry a `Renumbered:` line in their header. Citations written
before 2026-09-17, including the sections of `CHANGELOG.md` for releases
before 1.3.5-evolve, use their former numbers:

| Record | Former number | The record that keeps the former number |
|---|---|---|
| [0016](0016-ad-alt-architect.md) — Staged dense-tensor reverse-mode AD and `value_and_grad` | 0002 | [0002](0002-ad-staged-dense-kernels.md) — Dense tensor AD nodes and a staged value-and-grad kernel |
| [0017](0017-stochastic-binary-lambda-calculus.md) — Stochastic Binary Lambda Calculus | 0011 | [0011](0011-guest-collector-adapter.md) — Hosted guest collectors over OALR regions |
| [0018](0018-signed-curvature-stereographic-geometry.md) — Signed-curvature stereographic geometry | 0012 | [0012](0012-object-abi-staged-migration.md) — Object ABI staged migration |

## Status vocabulary

The `Status:` line of a record uses one of these forms, in the header style the
record already has:

| Form | Meaning |
|---|---|
| `Proposed` | The decision is written down and nothing of it is in the tree. |
| `Accepted` | The decision is ruled; the record names the release its implementation targets. |
| `Accepted — partially implemented: <slice>; remaining stages Proposed` | The named stage or slice is in the tree, and the line names the file or module that proves it. The other stages stay in the record as planned work. |
| `Accepted — implemented in <release>` | The decision is fully realised; the line names the file or symbol that carries it. |
| `Superseded by <record or artifact>` | Another record or a maintained artifact replaces this one. The superseded record stays in the directory. |

A status line claims an implementation only with a pointer that exists: a file
path and, where one applies, a symbol. The pointer is checked against the tree
when the line is written.

## Registering a record with ICC

The ICC registry under `.icc/adrs/` holds one JSON claim per record, which is
what `icc citation-binding` resolves an `ADR-NNNN` citation against. After
adding a record or changing a status:

1. Import the directory. Every `NNNN-*.md` file becomes (or refreshes) one
   `.icc/adrs/ADR-NNNN-<title-slug>.json` entry whose `source_path` is the
   markdown file; this page has no number and is skipped.

   ```sh
   icc adr import-markdown --repo <alias> --dir docs/design/adr --no-write --format markdown
   icc adr import-markdown --repo <alias> --dir docs/design/adr
   ```

2. Set the registry status. The importer recognises a status only when the
   whole value is one registry word (`proposed`, `accepted`, `rejected`,
   `superseded`, `deprecated`) on a `- Status:` list item, and records
   `proposed` otherwise, so every `Accepted — ...` and `Superseded ...` record
   is set explicitly after each import:

   ```sh
   icc adr update --repo <alias> --id ADR-0013 --status accepted
   icc adr update --repo <alias> --id ADR-0003 --status superseded
   ```

3. Remove an entry whose record was renamed or retitled, because the entry
   file name contains the title slug and the importer writes a second file
   instead of replacing the first:

   ```sh
   icc adr delete --repo <alias> --id <stale id>
   ```

4. Check the result. The list has one row per record, every id equals the
   record's number, and no id ends in `-dupN` (the importer's marker for two
   files sharing a number):

   ```sh
   icc adr list --repo <alias> --format markdown
   icc citation-binding --repo <alias> --no-memory --format markdown
   ```
