# Eshkol Test Coverage

## v1.4.1-connection final-source qualification contract

Publication requires
<!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record --> and
<!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record -->
at the final source commit, with independent exact-commit evidence, 100%
execution-backed language coverage (1,840/1,840 declared constructs, 0 deficit),
and an ICC ready/100 verdict.

v1.4.0-connection shipped on 2026-12-16 (integration PR #956 merged into
`master` at `b4eac7abd`, passing 36/36 CI checks in
[CI run](https://github.com/tsotchke/eshkol/actions/runs/45713545739)). Final
v1.4.1-connection publication requires fresh exact-commit qualification at the
tagged commit (`tests/coverage/release_record.json`).

### v1.3.6-evolve historical preparation records

The [earlier v1.3.6 preparation run](https://github.com/tsotchke/eshkol/actions/runs/37562959029)
passed all 787 configured CTest cases and all 405 VM parity cases on its own
frozen source and build cohort. The [subsequent v1.3.6 preparation run](https://github.com/tsotchke/eshkol/actions/runs/38657799489)
passed all 823 configured CTest cases and all 411 VM parity cases on its own
frozen source and build cohort before v1.3.6-evolve shipped on 2026-10-19.

## v1.3.5-evolve historical coverage

**Version**: v1.3.5-evolve
**Last Updated**: 2026-09-22
**Status**: orchestrated suites at 100% pass rate on the verified release gates

**Release evidence (v1.3.5-evolve)**: aggregate suite **46/46
suites** and **1,020/1,020** individual tests; the full CTest suite; the value-position and compound-accessor regression is green; executable language coverage
**1,115/1,115**; the VM parity differential passed 388 checks
over a **961-row** manifest (604
`vm-supported`, 46 `native-only-justified`, 311 `gap`) plus its
gap-disposition sidecar (the 338/338, 194/194 and 188/188 figures that older
documents quote are superseded: each was measured over a smaller corpus); runtime smoke probes **87/87**; Taylor monomorphization equivalence **441/441** under both JIT and AOT; qLLM oracle gate **12/12** across six exporters. The Release workflow
regenerates these figures from the tagged commit, and the ICC readiness verdict
is bound to that exact checkout: publication requires `ready` at 100.
The scheduled pillar lanes carry the SICP full-book gate at **88/88** probes
across all five chapters under both `-r` and AOT, and the reference-Scheme
differential oracle at **34/34 AGREE** against chibi-scheme 0.12.0.
See [TESTING.md](TESTING.md) for how each gate is run and
[VM_PARITY.md](VM_PARITY.md) for the parity contract.

**Additional verification**: `scripts/run_all_tests.sh` passes every suite and
its self-reported individual tests; the v1.2 edge/security suite, the standalone
VM source suite, the VM C API suite, CTest, and the stress tests all pass. The
regression gates include, since v1.3.4, iter-scope partial reclamation
(`iter_scope_partial_reclaim`), the `parallel-map` scope-reclaim race
(`parallel_map_scope_reclaim_race`), the 25-check gradient-through-callable
suite, the Ozaki-II exact/fast GEMM correctness gates, `i128` native+VM parity,
and the tensor-matmul VM parity corpus (`31_tensor_matmul`).

Since v1.3.5 they also include the assurance-gate family (every
`scripts/check_*.py` and `scripts/gate_*.py`, each self-testing), the VM
region-evacuator memory gates, the leak-detector self-test and leak audit, the
closed-enum exhaustive-dispatch gate, the AD exactness and one-pass gradient
gates, the AD carrier gate, the node-identity and object-ABI baselines, the
linear-`Qubit` engine-parity gate, the continuations suite with its
fail-closed normalisation check (`continuation_normalizer_failure`), the GPU
correctness gate with its must-fail canary, the language-coverage hook-guard
and determinism tests (`language_coverage_hook_guard_test`,
`language_coverage_determinism_test`), the exact engine-parity floors
(`tests/vm_parity/ENGINE_PARITY_BASELINE.json`, 321/1,139 overall and 155/473
high-risk), the documentation example gate over the scopes in
`GATED_SCOPES` (`doc_example_gate_selftest`, `doc_example_gate_tutorials`),
the release-record consistency gate (`scripts/check_surface_counts.py`), the
changelog completeness gate (`scripts/check_changelog_completeness.py`), the
documentation front-matter gate (`scripts/check_doc_front_matter.py`), the
release evidence-path recipe test
(`tests/toolchain/test_v1_3_release_evidence_recipe.py`), and the release
invariant probes and receipt contracts (`test_release_invariant_contracts`,
`test_release_probe_receipts`, `wasm_flat_ad_import_test`). See
[TESTING.md](TESTING.md).

---

## Test Execution

All 46 suites are orchestrated by `scripts/run_all_tests.sh`, which invokes each
suite script in sequence, aggregates pass/fail counts, and reports individual
failing tests at the bottom of its output. Each suite can also be run
independently.

```bash
# Run all 46 suites
./scripts/run_all_tests.sh

# Run the v1.2 edge/security suite
./scripts/run_v1_2_edge_cases_tests.sh

# Run compiler/runtime stress tests
./scripts/run_stress_tests.sh

# Run the standalone bytecode VM suite
./scripts/run_vm_tests.sh

# Run a single suite
./scripts/run_autodiff_tests.sh
```

Programs are compiled with `eshkol-run`, linked against `build/stdlib.o`, and the
resulting binary is executed. A test passes if it compiles, runs to completion
without segfault, and produces no `FAIL:` assertion lines in its output.

---

## Bytecode VM Tests

The bytecode VM (`lib/backend/eshkol_vm.c` unity build) has its own
comprehensive test suite:

| Gate | Result | Description |
|------|--------|-------------|
| `scripts/run_vm_tests.sh` | 50/50 source tests | Standalone VM source programs with verified output capture |
| `build/test_vm_c_api` | 81/81 checks | Public C ABI, in-memory chunks, host native callbacks, futures |
| `ctest --test-dir build` | <!-- release-record:ctest-cell -->1,936/1,936 tests<!-- /release-record --> required | The whole CTest suite, including the VM standalone smoke target; gated by `scripts/run_ctest_gate.sh` and read by the release oracle |

Primary test command:
```bash
./scripts/run_vm_tests.sh
```

The release gate also builds and runs `build/test_vm_c_api`, which currently
passes 81/81 checks, and includes the VM CTest smoke in the CTest
result.

Coverage includes: arithmetic (int/float/rational/complex/bignum), strings (append/ref/substring/upcase/split/join), lists (map/filter/fold/sort/assoc/member), closures (capture/mutation/composition), control flow (call/cc/guard/raise/dynamic-wind/values), automatic differentiation (derivative/gradient via dual numbers), consciousness engine (KB/factor-graph/workspace), and R7RS forms (let/letrec/named-let/do/cond/case-lambda/quasiquote).

---

## Test Suite Overview

> **Provenance note.** The per-suite `Tests` column is deliberately `--`: the
> aggregate runner does not emit a stable machine-readable per-suite test
> count, so an old hand-entered number would be a false current claim. The
> suite inventory itself is generated from `TEST_SCRIPTS` and checked by
> `python3 scripts/check_test_coverage.py`; regenerate a machine-readable
> inventory with `python3 scripts/generate_test_coverage.py`. The gated figure
> above (46 suites) is the one `scripts/run_all_tests.sh` reports and the
> release oracle consumes.

| # | Suite | Script | Tests | Coverage |
|---|-------|--------|------:|----------|
| 1 | Features | `run_features_tests.sh` | -- | R7RS wave 2/3, bytevectors, bitwise ops, char/type predicates, trigonometric/hyperbolic functions, pattern matching, stress tests |
| 2 | Stdlib | `run_stdlib_tests.sh` | -- | Standard library functions: CSV parsing, string operations with closures, list queries, atomic file writes, refactoring regression |
| 3 | Lists | `run_list_tests.sh` | -- | Cons cells, car/cdr, map, filter, fold, for-each, apply, assoc, variadic operations, homoiconicity, arena cons, tagged cons (Phase 3B) |
| 4 | Memory | `run_memory_tests.sh` | -- | OALR linear types, double-move detection, use-after-move detection, borrow checker, arena regions |
| 5 | Modules | `run_modules_tests.sh` | -- | `require`/`provide`, symbol visibility, circular dependency detection, stdlib module loading |
| 6 | Types | `run_types_tests.sh` | -- | HoTT type system, type annotations, type introspection, predicate matrix, symbol ops, list element types, hash table types, mixed-type stress |
| 7 | Type System | `run_typesystem_tests.sh` | -- | Static type checker: strict/gradual mismatch detection, unsafe suppression, arity checking, negative indexing, backward inference, nested expression checking, false-positive avoidance |
| 8 | Autodiff | `run_autodiff_tests.sh` | -- | Forward-mode AD, reverse-mode AD, gradient composition, Jacobian, Hessian, vector calculus, dual numbers, computational graph construction, backward pass validation, tensor-AD integration |
| 9 | ML | `run_ml_tests.sh` | -- | Tensor operations, matmul, transpose, convolution, pooling, activations (SiLU, SIMD), statistics, random tensors, covariance/correlation, bitwise tensor ops, optimizers, loss functions, weight initialization, LR schedulers, dataloaders, gradient utilities, transformers, linear algebra |
| 10 | Neural | `run_neural_tests.sh` | -- | Neural network layers, forward pass, backpropagation training, complete network construction |
| 11 | JSON | `run_json_tests.sh` | -- | JSON parsing, serialization, file I/O, large-document stress tests |
| 12 | System | `run_system_tests.sh` | -- | Hash tables (create, ref, set, int keys), display system, file I/O (inline, port-based, stress, trace) |
| 13 | Complex | `run_complex_tests.sh` | -- | Complex number arithmetic (Smith's formula division), FFT |
| 14 | C++ Types | `run_cpp_type_tests.sh` | -- | C++ unit tests for HoTT type checker and type system internals (compiled and run as native C++) |
| 15 | VM | `run_vm_tests.sh` | -- | Standalone bytecode VM source suite, including 50 source-level checks with verified output capture |
| 16 | Parser | `run_parser_tests.sh` | -- | Special forms, numeric literals, comments, s-expression roundtrip, string escapes, function shadowing, edge cases, `define`-in-`begin`, `letrec*` regression, nested `define`-in-`if` |
| 17 | Control Flow | `run_control_flow_tests.sh` | -- | `if`/`cond`, loops, recursion, `call/cc`, `dynamic-wind`, `call/cc`+`dynamic-wind` interaction, continuation edge cases, TCO validation, deep recursion (512 MB stack) |
| 18 | Logic | `run_logic_tests.sh` | -- | Unification, logic variables, knowledge base (`kb-assert!`/`kb-query`), factor graphs (`fg-add-factor!`/`fg-infer!`), global workspace (`ws-register!`/`ws-step!`), continuous learning |
| 19 | Bignum | `run_bignum_tests.sh` | -- | Arbitrary-precision integer arithmetic, edge cases (overflow, sign, exponentiation, mixed exact/inexact) |
| 20 | Rational | `run_rational_tests.sh` | -- | Exact fraction arithmetic, `rationalize`, comprehensive rational operations, comparison, conversion |
| 21 | Parallel | `run_parallel_tests.sh` | -- | `parallel-map`, `parallel-fold`, `parallel-filter`, `parallel-for-each`, `parallel-execute`, futures, flags-byte regression |
| 22 | Signal | `run_signal_tests.sh` | -- | DSP filters, comprehensive FFT (windowing, spectral analysis) |
| 23 | Optimization | `run_optimization_tests.sh` | -- | ML optimizer convergence: gradient descent, Adam, conjugate gradient |
| 24 | Examples | `run_examples_tests.sh` | -- | End-to-end example programs (compile + run validation); proprietary/unreleased examples are skipped |
| 25 | XLA | `run_xla_tests.sh` | -- | XLA/StableHLO tensor operations: C++ unit tests, matmul (basic, large, accuracy, special), transpose, shape ops, elementwise, reduce, dispatch threshold |
| 26 | GPU | `run_gpu_tests.sh` | -- | Metal/CUDA dispatch: elementwise, reduce, matmul, transpose, softmax/normalize, scale correctness, sf64 primitives (uniform/non-uniform), large matmul, diagnostics |
| 27 | Error Handling | `run_error_handling_tests.sh` | -- | `guard`/`raise`, advanced guard patterns, nested exceptions, bounds checking, division by zero, edge cases, stack overflow detection |
| 28 | Macros | `run_macros_tests.sh` | -- | `define-syntax`, `syntax-rules`, hygiene, `let-syntax`, nested patterns |
| 29 | REPL | `run_repl_tests.sh` | -- | Interactive evaluation: arithmetic, comparisons, booleans, conditionals, variables, functions, lambdas, `let`, lists, closures, stdlib, math, autodiff, vectors, types, complex numbers, REPL commands, hot reload, type predicates, stdlib combined |
| 30 | Web | `run_web_tests.sh` | -- | WASM compilation, HTTP client externs, canvas rendering; server checks run when local bind is available |
| 31 | TCO | `run_tco_tests.sh` | -- | Tail call optimization: 7 nested TCO patterns (mutual recursion, letrec, continuation-passing, accumulator, trampoline, A-normal form, CPS transform) |
| 32 | I/O | `run_io_tests.sh` | -- | String ports, `write`/`read` roundtrip, binary I/O, port edge cases |
| 33 | Benchmark | `run_benchmark_tests.sh` | -- | Performance regression: timing harness, tensor SIMD benchmark, BLAS matmul benchmark |
| 34 | Migration | `run_migration_tests.sh` | -- | Backward compatibility: pointer consolidation comprehensive test |
| 35 | Codegen | `run_codegen_tests.sh` | -- | LLVM IR generation correctness: integer ops, floating-point ops |
| 36 | Numeric | `run_numeric_tests.sh` | -- | Critical numeric regressions: bignum, rational, rounding, expt, min/max |
| 37 | v1.2 Edge Cases | `run_v1_2_edge_cases_tests.sh` | -- | v1.2 compiler/runtime hardening: REPL protocol, module parity, path hardening, arity, atomics, concurrency, Unicode, HTTP, image/ONNX/JSON schema, quasiquote, symbols, streams, subprocesses |

| 38 | qLLM Oracle | `run_qllm_oracle_tests.sh` | -- | qLLM bridge differential oracle: six exporters under JIT and AOT against stored golden vectors plus a self-checking finite-difference cross-check. Gate 12/12 on the release cut |
| 39 | Manifold | `run_manifold_tests.sh` | -- | Riemannian manifold operations: geodesics, exponential/logarithm maps, Frechet mean and its backward pass |
| 40 | VM Surface | `run_vm_surface_tests.sh` | -- | Self-checking bytecode-VM surface probes: each asserts against R7RS or a closed form inside one run, so a defect shared by native and the VM cannot pass by agreement. Wired as the `vm_surface_regression_suite` criterion |
| 41 | R7RS | `run_r7rs_tests.sh` | -- | R7RS-small conformance probes beyond the features suite |
| 42 | Surface Extension | `run_surface_extension_tests.sh` | -- | Newly public language surface, kept in step with the coverage manifest |
| 43 | FFI | `run_ffi_tests.sh` | -- | Foreign function interface: extern C calls, pointer marshalling, transitive agent-FFI link discovery |
| 44 | Codegen Opt-Level | `run_codegen_optlevel_tests.sh` | -- | Codegen equivalence across optimisation levels: AOT-O0 vs AOT-O2 vs JIT |
| 45 | SICP Full-Book Gate | `test_run_sicp_smoke_gate.sh` | -- | The SICP full-book gate: 88 probes across all five chapters under both `-r` and AOT, zero xfail, zero XPASS |
| 46 | Continuations | `run_continuation_tests.sh` | -- | Multi-shot re-entrant continuations on native JIT, native AOT and the bytecode VM: re-entry after the capturing frame has returned, `dynamic-wind` rerooting per R7RS 6.10, and capture inside a `with-region` extent (#491) |

**Total**: **46 suites** on the v1.3.5-evolve cut (the gated figure, reported by `scripts/run_all_tests.sh`). The individual-test total must be regenerated by a full suite run on this cut before it is quoted. The previous 770 figure predates the continuations suite (#491).

---

## Suite Descriptions

### 1. Features (`tests/features/`)

Language-level feature tests spanning R7RS compliance waves and stress testing. Wave 2
covers bytevectors, bitwise operations, character predicates, and type predicates.
Wave 3 adds trigonometric/hyperbolic functions, data encoding, port predicates,
environment system access, and quantum random. Stress tests exercise closure-autodiff
interaction, extreme mathematical operations, and mixed-feature scenarios. Pattern
matching and exception handling have baseline coverage here (with deeper coverage in
their dedicated suites).

Key files: `r7rs_wave2_test.esk`, `r7rs_wave3_comprehensive_test.esk`,
`bytevector_test.esk`, `bitwise_ops_test.esk`, `char_predicates_comprehensive_test.esk`,
`type_predicates_test.esk`, `trig_hyperbolic_test.esk`, `pattern_matching_test.esk`,
`extreme_stress_test.esk`

### 2. Stdlib (`tests/stdlib/`)

Validates the precompiled standard library (`build/stdlib.o`). Tests cover CSV
parsing, string operations with closure arguments, list query functions, atomic
file writes with exception cleanup, and refactoring regression (ensuring symbol
renaming across modules preserves semantics). All stdlib functions are compiled
from `.esk` source in `lib/core/` and linked via `LinkOnceODRLinkage`.

Key files: `csv_comprehensive_test.esk`, `strings_closure_test.esk`,
`query_only_test.esk`, `atomic_file_test.esk`, `refactor_test.esk`

### 3. Lists (`tests/lists/`)

The largest suite (129 tests). Covers the complete cons cell implementation:
`car`, `cdr`, `cons`, `list`, `list*`, `append`, `reverse`, `map`, `filter`,
`fold-left`, `fold-right`, `for-each`, `assoc`, `member`, `apply`. Includes
tagged cons (Phase 3B), multi-list map, variadic operations, higher-order
function composition, homoiconicity (`lambda-sexpr`), arena-allocated cons cells,
binary search, and polymorphic list functions. Debug and phase-specific regression
tests ensure no regressions across the tagged-value cons cell evolution.

Key files: `comprehensive_list_test.esk`, `map_comprehensive_test.esk`,
`phase3_polymorphic_completion_test.esk`, `lambda_sexpr_homoiconic_test.esk`,
`for_each_test.esk`, `assoc_test.esk`, `higher_order_test.esk`

### 4. Memory (`tests/memory/`)

Tests the Ownership-Aware Linear Resource (OALR) memory system. Validates
compile-time detection of double-move errors, use-after-move violations, and
mutation during active borrows. Positive tests confirm that correct linear type
usage compiles and runs without error. Arena region tests verify scoped
allocation and deallocation.

Key files: `double_move.esk`, `use_after_move.esk`, `move_while_borrowed.esk`,
`valid_ownership.esk`, `region_test.esk`

### 5. Modules (`tests/modules/`)

Exercises the `require`/`provide` module system. Tests basic module loading,
symbol visibility enforcement (ensuring unexported symbols are inaccessible),
circular dependency detection (compile-time error), and standard library module
import. The precompiled module discovery system (`collect_all_submodules`) is
implicitly tested through `stdlib_test.esk`.

Key files: `module_test.esk`, `visibility_test.esk`, `visibility_fail_test.esk`,
`cycle_test.esk`, `stdlib_test.esk`

### 6. Types (`tests/types/`)

Validates the HoTT (Homotopy Type Theory) type system at runtime. Tests type
annotations, type introspection (`type-of`), the complete type predicate matrix
(`number?`, `string?`, `pair?`, `vector?`, `symbol?`, etc.), symbol operations,
list element type propagation, and hash table type handling. Includes 2 C++ unit
tests (`hott_types_test.cpp`, `type_checker_test.cpp`) that test the type
checker internals directly.

Key files: `hott_comprehensive_test.esk`, `type_predicate_matrix_test.esk`,
`type_annotations_test.esk`, `type_introspection_test.esk`, `symbol_ops_test.esk`

### 7. Type System (`tests/typesystem/`)

Static type checker diagnostic tests. Each test is designed to trigger (or
not trigger) specific compile-time type errors. Covers strict mode type mismatch,
gradual mode relaxation, `unsafe` suppression of type errors, arity mismatch
detection, negative index rejection, backward type inference, nested expression
type checking, and false-positive avoidance (ensuring valid programs are not
rejected).

Key files: `type_mismatch_strict_test.esk`, `type_mismatch_gradual_test.esk`,
`unsafe_suppresses_test.esk`, `arity_mismatch_test.esk`, `backward_inference_test.esk`,
`no_false_positive_test.esk`

### 8. Autodiff (`tests/autodiff/`)

Automatic differentiation coverage spans forward-mode dual numbers, reverse-mode computational graphs with backward passes, and vector calculus operations: gradient, Jacobian, and Hessian. Tests cover the full AD pipeline, addressing type detection, graph construction, backward pass correctness, tensor integration, gradient composition, closure capture under AD, let-binding interaction, and nested lambda differentiation. Validation tests (`validation_01` through `validation_04`) serve as a structured regression suite.

Key files: `validation_01_type_detection.esk`, `validation_02_graph_construction.esk`,
`validation_03_backward_pass.esk`, `validation_04_tensor_integration.esk`,
`phase4_vector_calculus_test.esk`, `test_gradient_composition.esk`,
`autodiff_edge_test.esk`

### 9. ML (`tests/ml/`)

Machine learning primitives and training infrastructure. Covers tensor
operations (matmul, transpose, dot product, reshape, arange), activations
(ReLU, sigmoid, tanh, SiLU with SIMD), convolution, pooling, statistics
(mean, variance, covariance, correlation), random tensor generation,
optimizers (SGD, Adam), loss functions (MSE, cross-entropy), weight
initialisation (Xavier, He), learning rate schedulers, data loaders,
gradient utilities, and transformer building blocks (attention, layer norm).

Key files: `impressive_demo.esk`, `matmul_test.esk`, `transformer_test.esk`,
`optimizer_test.esk`, `loss_functions_test.esk`, `activations_comprehensive_test.esk`,
`linalg_test.esk`, `dataloader_test.esk`, `lr_scheduler_test.esk`

### 10. Neural (`tests/neural/`)

End-to-end neural network tests. Validates complete network construction,
forward pass computation, backpropagation training loops, and minimal
network configurations. These tests exercise the full stack from tensor
allocation through closure-based layer composition to gradient-driven
weight updates.

Key files: `nn_working.esk`, `nn_training.esk`, `nn_computation.esk`,
`nn_complete.esk`, `nn_minimal.esk`, `nn_simple.esk`

### 11. JSON (`tests/json/`)

JSON parsing, serialisation, and file I/O. Tests cover parsing JSON strings
into Eshkol values, generating JSON from native data structures, reading/writing
JSON files, and stress testing with large documents.

Key files: `json_test.esk`, `json_file_io_test.esk`, `json_stress_test.esk`

### 12. System (`tests/system/`)

System-level operations: hash tables (creation, reference, mutation, integer
keys, simple and complex operations), display formatting, and file I/O through
multiple interfaces (inline, port-based, stress, trace). The file I/O tests
exercise both the R7RS port system and direct file operations.

Key files: `hash_test.esk`, `hash_ref_test.esk`, `hash_set_test.esk`,
`file_io_port_test.esk`, `file_io_stress_test.esk`, `system_test.esk`

### 13. Complex (`tests/complex/`)

Complex number arithmetic using the heap-allocated `{real:f64, imag:f64}`
representation (type tag 7). Tests cover addition, subtraction, multiplication,
division (Smith's formula for overflow-safe division), magnitude, and FFT
(Fast Fourier Transform) as a practical application.

Key files: `complex_arithmetic_test.esk`, `fft_test.esk`

### 14. C++ Types (`tests/types/*.cpp`)

Native C++ unit tests compiled and executed outside the Eshkol compiler pipeline.
These test the HoTT type checker implementation (`hott_types.cpp`) and type
checker internals (`type_checker.cpp`) directly, catching regressions in the C++
type system infrastructure that would not surface through `.esk` tests alone.

Key files: `hott_types_test.cpp`, `type_checker_test.cpp`

### 15. VM (`lib/backend/eshkol_vm.c`, `tests/vm/`)

Standalone bytecode VM tests. The release runner builds the VM target and runs
the embedded source-level suite with output capture enabled, currently verifying
50 source programs as a single aggregate suite item. The VM C API is additionally
validated by `build/test_vm_c_api`, which is part of the release gate but not
counted as a separate `run_all_tests.sh` suite row.

Key files: `lib/backend/eshkol_vm.c`, `tests/vm/`

### 16. Parser (`tests/parser/`)

Parser edge cases and regression tests. Covers special forms (`let`, `letrec`,
`letrec*`, `begin`, `if`, `cond`, `define`), numeric literal formats, comments
(line and block), s-expression roundtrip fidelity, string escape sequences,
function shadowing, `define`-in-`begin` hoisting, `letrec*` body reordering
regression (the define-hoisting bug), and nested `define`-in-`if` rejection.

Key files: `special_forms_test.esk`, `letrec_star_regression_test.esk`,
`define_in_begin_test.esk`, `nested_define_in_if_test.esk`, `edge_cases_test.esk`,
`string_escapes_test.esk`

### 17. Control Flow (`tests/control_flow/`)

Control flow primitives from basic conditionals through first-class
continuations. Tests `if`/`cond` branching, loop constructs, general and
tail-recursive recursion, `call/cc` (first-class continuations), `dynamic-wind`
(entry/exit thunks), the interaction between `call/cc` and `dynamic-wind`,
continuation edge cases (multi-shot, escape), TCO validation, and deep
recursion under the 512 MB stack configuration.

Key files: `callcc_test.esk`, `dynamic_wind_test.esk`,
`callcc_dynamic_wind_test.esk`, `continuation_edge_test.esk`,
`tco_validation_test.esk`, `deep_recursion_test.esk`

### 18. Logic (`tests/logic/`)

Consciousness engine primitives. Tests logic variable creation and unification,
substitution walking, knowledge base construction and querying (`kb-assert!`,
`kb-query`), factor graph belief propagation (`fg-add-factor!`, `fg-infer!`,
`fg-update-cpt!`), global workspace theory (`ws-register!`, `ws-step!` with
softmax competition), free energy / expected free energy computation, and
continuous learning (CPT mutation with belief reconvergence).

Key files: `logic_var_test.esk`, `unification_test.esk`, `kb_test.esk`,
`inference_test.esk`, `workspace_test.esk`, `continuous_learning.esk`

### 19. Bignum (`tests/bignum/`)

Arbitrary-precision integer arithmetic via the C runtime dispatch layer
(`eshkol_bignum_binary_tagged`, `eshkol_bignum_compare_tagged`). Tests cover
basic bignum operations, edge cases (overflow from int64 to bignum, sign
handling, exponentiation via repeated squaring, mixed bignum+double
promotion per R7RS exact/inexact rules, `number->string`/`string->number`
roundtrip for large integers).

Key files: `bignum_test.esk`, `bignum_edge_cases_test.esk`

### 20. Rational (`tests/rational/`)

Exact fraction arithmetic (`rational.h`/`rational.cpp`). Tests rational
construction, arithmetic operations (add, subtract, multiply, divide),
comparison (via `eshkol_rational_compare_tagged_ptr`), conversion to/from
other numeric types, `rationalize` (R7RS), and comprehensive edge cases
(zero denominator, negative fractions, GCD reduction, mixed rational/integer
operations).

Key files: `rational_arithmetic_test.esk`, `rational_comprehensive_test.esk`,
`rationalize_test.esk`

### 21. Parallel (`tests/parallel/`)

Parallel execution primitives. Tests `parallel-map`, `parallel-fold`,
`parallel-filter`, `parallel-for-each`, `parallel-execute` (fork-join), and
futures (async/await). Worker functions use `LinkOnceODRLinkage` to avoid
duplicate symbol errors across compilation units.

Key files: `parallel_map_test.esk`, `parallel_fold_test.esk`,
`parallel_filter_test.esk`, `parallel_for_each_test.esk`,
`parallel_execute_test.esk`, `futures_test.esk`

### 22. Signal (`tests/signal/`)

Digital signal processing library tests. Covers DSP filters (FIR/IIR
construction and application) and comprehensive FFT testing (windowing
functions, spectral analysis, inverse FFT, frequency-domain operations).

Key files: `filters_test.esk`, `fft_comprehensive_test.esk`

### 23. Optimization (`tests/ml/`)

ML optimizer convergence tests. Validates that gradient descent, Adam,
and conjugate gradient optimizers converge on known objective functions
within expected iteration bounds.

Key files: `optimization_test.esk`

### 24. Examples (`examples/`)

End-to-end example program validation. The test script compiles and runs every `.esk` file in the `examples/` directory, verifying that example programs remain functional as the compiler evolves. The current public examples cover hello-world, autodiff, tensors, parallelism, consciousness, and a milli-magnetic Bohrification sketch. Proprietary/unreleased examples are explicitly skipped by the script.

### 25. XLA (`tests/xla/`)

XLA (Accelerated Linear Algebra) backend tests via the StableHLO emitter.
Tests include native C++ unit coverage plus language-level matmul at multiple
scales (basic, large, accuracy, special cases), transpose, shape operations,
elementwise operations, reduce, and dispatch threshold behaviour (ensuring XLA
is only invoked when tensor dimensions exceed the cost-model threshold).

Key files: `matmul_test.esk`, `matmul_basic.esk`, `matmul_large.esk`,
`matmul_accuracy.esk`, `elementwise_test.esk`, `reduce_test.esk`,
`transpose_test.esk`, `shape_ops_test.esk`, `dispatch_threshold_test.esk`

### 26. GPU (`tests/gpu/`)

Metal (macOS) and CUDA (Linux) GPU compute dispatch tests validate correctness of GPU-offloaded operations: elementwise arithmetic, reduce (sum/product/min/max), matrix multiplication, transpose, softmax, normalize, and scale. These tests include sf64 (simulated float64 on GPU) primitive tests for both uniform and non-uniform workloads, large matmul dispatch, and diagnostic output. Backend admission and the cost model decide whether a particular call runs on a GPU. A successful tensor result alone does not prove GPU dispatch.

Browser coverage is separate. `tests/webgpu/webgpu_regressions_test.mjs` checks tier admission and CPU fallback without a browser. `tests/webgpu/webgpu_live_test.mjs` checks device limits, tiling, and JSPI in Chrome. `scripts/lib/webgpu_diff_runner.mjs` compares sf64 kernels with CPU results and fails on zero dispatches or injected corruption. `tests/webgpu/webgpu_vm_test.mjs` compares the attached browser VM with its unattached CPU run, including a guard after a suspended GPU operation.

Runtime regressions also exercise `region_promotion_failure_test` with injected
allocation failures, `malformed_shape_matrix` on native JIT, AOT, desktop VM,
and browser VM, and the record, hash-table, and standard-port VM parity
fixtures. These assert error and value behaviour rather than treating shared
output alone as proof of correct dispatch.

Key files: `gpu_test.esk`, `elementwise_correctness_test.esk`,
`reduce_correctness_test.esk`, `matmul_correctness_test.esk`,
`transpose_correctness_test.esk`, `softmax_normalize_test.esk`,
`sf64_primitives_test.esk`, `gpu_diagnostic_test.esk`

### 27. Error Handling (`tests/error_handling/`)

Exception handling via R7RS `guard`/`raise`. Tests basic exception throwing
and catching, advanced guard clause patterns (multiple conditions,
re-raising), nested exception handlers, bounds checking (vector and string
index validation), division by zero detection, edge cases in guard
evaluation order, and stack overflow detection with graceful recovery.

Key files: `exception_test.esk`, `guard_advanced_test.esk`,
`exception_nesting_test.esk`, `bounds_check_test.esk`,
`division_by_zero_test.esk`, `guard_edge_test.esk`, `stack_overflow_test.esk`

### 28. Macros (`tests/macros/`)

Hygienic macro system tests. Covers `define-syntax`/`syntax-rules` basic
expansion, minimal macro usage, macro-free baseline, `let-syntax` (locally
scoped macros), and nested pattern matching within macro templates.

Key files: `basic_macro_test.esk`, `let_syntax_test.esk`,
`nested_pattern_test.esk`, `minimal_macro_test.esk`, `no_macro_test.esk`

### 29. REPL (`tests/repl/`)

Interactive REPL (Read-Eval-Print Loop) evaluation tests, run via the
LLJIT-based `eshkol-repl`. Tests are numbered sequentially and cover
arithmetic, comparisons, booleans, conditionals, variable binding,
function definition, lambdas, `let` forms, lists, closures, stdlib
access, math functions, autodiff, vectors, types, complex numbers,
REPL-specific commands, hot reload, type predicates, and stdlib
combined operations. The REPL JIT uses `CodeGenOptLevel::None` to
match precompiled stdlib ABI.

Key files: `01_arithmetic.esk` through `19_stdlib_combined.esk`

### 30. Web (`tests/web/`)

Web/HTTP client tests. Validates WASM compilation, the extern-based HTTP client
interface, and canvas rendering primitives. The server probe uses an isolated
high port when local bind is available and reports a clean skip when the host
environment prevents binding sockets.

Key files: `web_extern_test.esk`, `web_canvas_test.esk`

### 31. TCO (`tests/tco/`)

Tail call optimisation validation. A single test file exercises 7 distinct TCO patterns: mutual recursion, `letrec`-bound tail calls, continuation-passing style, accumulator pattern, trampoline pattern, A-normal form, and CPS transform. It checks that the save and restore of `tco_context_` in `binding_codegen.cpp` prevents corruption of nested letrec TCO context.

Key files: `nested_tco_test.esk`

### 32. I/O (`tests/io/`)

Input/output system tests. Covers string ports (in-memory I/O), `write`/`read`
roundtrip fidelity (ensuring serialised values can be parsed back), binary I/O
(byte-level read/write), and port edge cases (EOF handling, port predicate
dispatch with flag bits).

Key files: `string_port_test.esk`, `write_test.esk`, `read_test.esk`,
`binary_io_test.esk`, `port_edge_test.esk`

### 33. Benchmark (`tests/benchmark/`, `tests/benchmarks/`)

Performance regression tests. The timing harness validates compilation and
execution of benchmark infrastructure. SIMD and BLAS benchmarks verify that
tensor operations dispatch to optimised paths (Apple Accelerate AMX for
matmul, SIMD for elementwise) and produce correct results under performance
workloads.

Key files: `timing_test.esk`, `tensor_simd_benchmark.esk`,
`blas_matmul_benchmark.esk`

### 34. Migration (`tests/migration/`)

Backward compatibility tests ensuring that code written against earlier
versions of the tagged value ABI continues to function after internal
refactoring. The pointer consolidation test validates that the transition
from multiple pointer representations to a unified scheme preserves
runtime semantics.

Key files: `pointer_consolidation_comprehensive_test.esk`

### 35. Codegen (`tests/codegen/`)

LLVM IR generation correctness tests. Validates that the arithmetic
codegen layer (`ArithmeticCodegen`) produces correct LLVM IR for
integer operations (add, sub, mul, div, mod, comparisons) and
floating-point operations (add, sub, mul, div, transcendental
functions). Tests are organised under `codegen/arithmetic/`.

Key files: `arithmetic/integer_ops_test.esk`, `arithmetic/float_ops_test.esk`

### 36. Numeric (`tests/numeric/`)

Critical numeric regression tests. Covers exact/inexact edges, bignum and
rational interoperability, rounding behaviour, exponentiation, min/max
comparisons, and historical numeric bugs that cut across the lower-level
numeric tower suites.

Key files: `tests/numeric/`

### 37. v1.2 Edge Cases (`tests/v1_2_edge_cases/`)

The v1.2 hardening suite concentrates bug-fix regressions and compiler surface
stress that do not fit cleanly in one older subsystem runner. It covers REPL
machine-mode protocol behaviour, AOT/JIT module parity, path hardening, procedure
arity, concurrency primitives, hash-table mutation under parallelism, atomic file
updates, image/ONNX/JSON schema helpers, Unicode and URL handling, reader and
quasiquote hardening, subprocess argv handling, symbol consistency, stream
primitives, HTTP server behaviour, and a broad compiler-surface stress file.

Key files: `compiler_surface_stress_test.esk`,
`parallel_ad_worker_init_test.esk`, `http_server_smoke_test.sh`,
`repl_machine_mode_protocol_test.sh`

---

## Supplementary Test Directories

The following directories contain tests that are exercised by existing suite
scripts or serve as regression/debug artefacts. They do not have dedicated
runner scripts but contribute to overall coverage:

| Directory | Files | Notes |
|-----------|------:|-------|
| `tests/autodiff_debug/` | 2 | AD debug/regression (run by autodiff suite) |
| `tests/closures/` | 1 | Closure edge cases (run by features suite) |
| `tests/collections/` | 2 | Empty collection and tensor edge cases |
| `tests/integration/` | 1 | Cross-subsystem integration (autodiff + tensor) |
| `tests/numeric/` | 7 | Numeric edge cases: infinity/NaN, integer boundaries, rational edges, mixed exact/inexact, complex edges, rounding, critical regressions |
| `tests/string/` | 3 | String operations: empty string edge cases, boundary conditions, comprehensive ops |

---

## Coverage by Subsystem

> Same provenance caveat as the suite table: these per-subsystem counts are the
> v1.1-era inventory. The gated total is 46 suites.

| Subsystem | Suites | Total Tests |
|-----------|-------:|------------:|
| Core Language (features, lists, macros, control flow, TCO) | 5 | 170 |
| Type System (HoTT, predicates, static checker, C++ type units) | 3 | 21 |
| Numeric Tower (bignum, rational, complex, numeric regressions) | 4 | 14 |
| Automatic Differentiation | 1 | 54 |
| Machine Learning (tensors, neural, optimizers) | 3 | 44 |
| I/O and Serialization (system file I/O, JSON, string ports) | 3 | 21 |
| Module System and Stdlib | 2 | 16 |
| Memory Management (OALR, arenas) | 1 | 6 |
| Hardware Acceleration and Parallelism (GPU, XLA, parallel, signal) | 4 | 35 |
| Consciousness Engine (logic, inference, workspace) | 1 | 6 |
| REPL, Web, and VM | 3 | 23 |
| Compiler Internals (parser, codegen, migration) | 3 | 15 |
| Error Handling | 1 | 7 |
| Examples and Benchmarks | 2 | 9 |
| v1.2 Edge/Security Hardening | 1 | 87 |

---

## See Also

- [Testing and Adversarial Harnesses](TESTING.md) -- how every gate above is run
- [VM Parity](VM_PARITY.md) -- the bytecode-VM parity ratchet and manifest
- [V1.1 Scope](V1.1_SCOPE.md) -- Release scope and feature inventory
- [Feature Matrix](FEATURE_MATRIX.md) -- Implementation status per feature
- [Architecture](ESHKOL_V1_ARCHITECTURE.md) -- System architecture reference
