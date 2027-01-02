# Eshkol Documentation Index

This page is the hub for every document under `docs/` (and the adjacent
`examples/`, `tests/`, `tools/`, `press/`, and `nix/` documentation). If you
followed a link from the repository root [README.md](../README.md), you are
one hop away from all of it. Start here if you are not sure where to look.

The sections below group documents by topic rather than by directory, because a few directories (`docs/breakdown/`, `docs/reference/*/`, `docs/platform/`) already contain their own local index page. This hub links to those index pages and lets them fan out to their siblings.

## Getting Started

- [QUICKSTART](QUICKSTART.md): 15-minute hands-on tutorial (lists to closures to tensors to gradients)
- [Tutorials index](tutorials/README.md): all 27 tutorials, from first program through full projects
- [First 5 Minutes](tutorials/00_FIRST_5_MINUTES.md): install, hello world, five wow moments
- [Complete example catalogue](EXAMPLES.md): source-backed descriptions, prerequisites, checks and run scope for every tracked program; 68 tracked examples (46 mathematics), each entry naming the published result it reproduces, its references, and its measured outcome at the release SHA ([docs/examples/measurements.json](examples/measurements.json))
- [Mathematics example catalogue](MATHEMATICS_EXAMPLES.md): algorithms, domains, arithmetic and limits, plus the authored JIT/AOT matrix, for the 46 mathematics programs among the 68 tracked examples
- [Examples](../examples/README.md): the runnable example collection (AD, parallelism, consciousness engine, streaming, simulation, quantum chemistry, and exact mathematics)
- [AI-driven mathematics examples](AI_MATHEMATICS_EXAMPLES.md): exact and AD-verified public witnesses, including the Jacobian counterexample, AlphaTensor factorisations, and a FunSearch cap set
- [Navier-Stokes examples](NAVIER_STOKES_EXAMPLES.md): residuals, scaling laws and similarity profiles; the authored 12-program/14-criteria/28-CTest matrix with native JIT and AOT variants
- [FAQ](FAQ.md): installation, troubleshooting, common questions
- [Upgrading to v1.4.1-connection](UPGRADING.md): what a program, a build or a contributor workflow meets across the v1.3.4 → v1.3.5 → v1.3.6 → v1.4.0 → v1.4.1-connection line
- [Troubleshooting](TROUBLESHOOTING.md): build and run problems with known causes: LLVM discovery, host compilers, `ESHKOL_PATH`, caches, stack size, Python bindings, Windows, WebAssembly
- [Glossary](GLOSSARY.md): the terms the documentation uses, each linked to its home page
- [Getting Started (breakdown)](breakdown/GETTING_STARTED.md): installation and first programs, implementation-level detail
- [Overview](breakdown/OVERVIEW.md): design philosophy and competitive positioning, start here for "why Eshkol"

## Language Guide & Reference

- [Language Guide](ESHKOL_LANGUAGE_GUIDE.md): tutorial-style introduction to the language
- [Language Reference index](reference/language/INDEX.md): complete, example-verified function and syntax reference (binding/mutation, control flow, error handling, pattern matching, modules, continuations, and more)
- [Complete Language Specification](COMPLETE_LANGUAGE_SPECIFICATION.md): full technical specification
- [Quick Reference](ESHKOL_QUICK_REFERENCE.md): one-page cheat sheet over the 1,144-builtin surface
- [API Reference](API_REFERENCE.md): comprehensive function documentation
- [Gradual typing guide](guide/GRADUAL_TYPING.md): annotations, what is checked where, function types, branch joins, loop typing, reading a diagnostic
- [WGSL artefact guide](guide/WGSL_ARTIFACT.md): derive a bounded polynomial with AD and compose its standalone evaluator with browser WebGPU kernels
- [Standard Library API index](reference/stdlib/INDEX.md): module-by-function map of the standard library (63 modules)
- [Standard Library API (v1.2 surface notes)](STDLIB_V1_2_API.md): stdlib module surfaces, including infrastructure modules
- [Static quantum circuits](reference/stdlib/quantum_circuit.md) - validated operation lists, a defined OpenQASM 3 export subset, logical counts, and independent oracle checks
- [Quantum landscape and roadmap](reports/quantum-2026-10-25/quantum-landscape.md) - historical 2026-10-25 source review of 25 systems and 100 measurable engineering or research targets; a baseline specification, not a completed feature list
- [Design Document](DESIGN.md): architecture and design rationale (last revised for v1.3.0-evolve)
- [Feature Matrix](FEATURE_MATRIX.md): implementation status table
- [Known Issues](KNOWN_ISSUES.md): current limitations and tracked open items
- [Scheme Compatibility](breakdown/SCHEME_COMPATIBILITY.md): R7RS compliance and migration guide
- [Function Composition](breakdown/FUNCTION_COMPOSITION.md): closures, lambda registry, mutable captures
- [Long-Running Loops](LONG_RUNNING_LOOPS.md): tail-call and loop behaviour for long-lived processes
- [Binary Lambda Calculus in Eshkol](guide/BINARY_LAMBDA_CALCULUS.md): the `core.blc` module: De Bruijn-indexed lambda terms as bit strings, encode/decode/reduce
- [Stochastic Binary Lambda Calculus](reference/stdlib/sblc.md): the `core.sblc` module: fair choice in the `sblc-v1` prefix code, seeded sampling, exact rational distributions under a step bound, the `2^-length` prior and exact conditioning (ADR-0017)

## Automatic Differentiation

- [Automatic Differentiation guide](guide/AUTOMATIC_DIFFERENTIATION.md): the full v1.3 AD surface: arbitrary order, exact, validated, tensor, sparse, checkpointed, example-driven
- [AD reference index](reference/ad/INDEX.md): machine-verified operator reference, fans out to:
  - [operators.md](reference/ad/operators.md): every AD operator, signatures, capture and composition rules
  - [architecture.md](reference/ad/architecture.md): forward jet, reverse tape, mixed reverse-over-forward mode
  - [support-matrix.md](reference/ad/support-matrix.md): the AD-oracle support matrix and open bugs
- [AD Taylor-Tower design](design/AD_TAYLOR_TOWER.md): arbitrary-order AD design (forward/Phase-0 POC, P1-P12 ledger)
- [Automatic Differentiation (breakdown)](breakdown/AUTODIFF.md): mathematical foundations and implementation (symbolic, forward, reverse modes)
- [AD Campaign](AD_CAMPAIGN.md): campaign tracking for the AD adversarial-testing pillars

## Mathematics

- [Mathematics guide](guide/MATHEMATICS.md): a reader's guide to computing mathematics in Eshkol: sites and sheaves, toposes and Kripke–Joyal semantics, rings, finite categories and Kan extensions, simplicial and homological algebra, Lawvere theories, Gröbner bases, and monoidal categories with ZX
- [nLab conformance report](reports/NLAB_CONFORMANCE.md): nLab claims turned into finite statements and decided exactly by the mathematics libraries, page by page

## VM, REPL, and Runtime

- [Runtime reference index](reference/runtime/INDEX.md): fans out to:
  - [eshkol-run](reference/runtime/eshkol-run.md): the compiler and JIT driver, every CLI flag
  - [eshkol-repl](reference/runtime/eshkol-repl.md): interactive REPL and the `--machine` EREPL protocol
  - [eshkol-vm-standalone](reference/runtime/eshkol-vm-standalone.md): the bytecode VM and ESKB binary format
  - [environment-variables.md](reference/runtime/environment-variables.md): the full user-facing environment variable set
  - [memory-model.md](reference/runtime/memory-model.md): tagged values, arena allocator, `with-region` semantics
  - [parallelism.md](reference/runtime/parallelism.md): `parallel-map`/`-fold`/`-filter`/`-execute`, work-stealing pool
  - [jit-internals.md](reference/runtime/jit-internals.md): run cache, stdlib object cache, large code model
- [Bytecode VM (breakdown)](breakdown/BYTECODE_VM.md): 73-opcode core interpreter, ESKB format, WebAssembly execution
- [REPL JIT (breakdown)](breakdown/REPL_JIT.md): LLVM OrcJIT, opt-level matching, stdlib preloading, hot reload
- [VM Parity](VM_PARITY.md): bytecode-VM vs native-codegen parity ratchet: 1,007 rows (1,007 `vm-supported`, 0 `native-only-justified`, 0 `gap`); <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record --> in v1.4.1-connection
- [VM Memory Ops as Weight Matrices](breakdown/VM_MEMORY_OPS_AS_WEIGHT_MATRICES.md): lifting VM opcodes into transformer weight constructions
- [Computable Transformer](breakdown/COMPUTABLE_TRANSFORMER.md): programs as neural network weight matrices, 6-layer transformer VM encoding
- [Command-Line Reference](breakdown/COMMAND_LINE_REFERENCE.md): complete flag reference for `eshkol-run` and `eshkol-repl`
- [Runtime Configuration](breakdown/RUNTIME_CONFIGURATION.md): environment variables, config files, resource limits

## Tensors and Machine Learning

- [Tensors reference index](reference/tensors/INDEX.md): fans out to:
  - [creation.md](reference/tensors/creation.md): `vector` vs `tensor`, literals, dtypes
  - [operations.md](reference/tensors/operations.md): shape ops, linear algebra, conv/pooling, attention, activations
  - [gpu.md](reference/tensors/gpu.md): GPU dispatch status, cost-model threshold
  - [ml-modules.md](reference/tensors/ml-modules.md): `ml.optimization`, `core.manifold`, `signal.fft`
- [Machine Learning (breakdown)](breakdown/MACHINE_LEARNING.md): 75+ ML builtins: activations, losses, optimizers, CNN layers, transformer ops
- [Vector Operations (breakdown)](breakdown/VECTOR_OPERATIONS.md): Scheme vectors vs. tensors
- [Signal Processing (breakdown)](breakdown/SIGNAL_PROCESSING.md): FFT/IFFT, window functions, FIR/IIR filters
- [Quantum RNG (breakdown)](breakdown/QUANTUM_RNG.md): quantum-inspired random number generation

## Numeric Tower

- [Exact Arithmetic (breakdown)](breakdown/EXACT_ARITHMETIC.md): bignum/rational numeric tower, overflow detection, R7RS exactness
- [Numeric tower (language reference)](reference/language/numeric-tower.md): user-facing numeric tower reference
- [Math Standard Library (breakdown)](breakdown/MATH_STDLIB.md): special functions, ODE solvers, statistics, PRNG

## Memory Management (OALR)

- [Memory Management (breakdown)](breakdown/MEMORY_MANAGEMENT.md): OALR system, arena allocation, linear types, reference counting
- [Memory model (runtime reference)](reference/runtime/memory-model.md): tagged values, arena allocator, `with-region`
- [core.memory faculty](reference/agent/memory-faculty.md): content-addressed, CRDT-merged event log
- [Constructor and exception-handler allocation hardening](allocation-hardening-followup.md): v1.3.6 follow-up: allocation-result checks in generated cons/vector/closure constructors and the per-thread allocation-failure condition

## Macros and Modules

- [Macros tutorial](tutorials/10_MACROS.md): pattern matching with ellipsis, hygienic expansion
- [Module System (breakdown)](breakdown/MODULE_SYSTEM.md): `require`/`provide`, precompiled stdlib, `LinkOnceODR` override
- [Module system (stdlib reference)](reference/stdlib/module-system.md): `require` resolution and `stdlib.o` precompilation
- [Special forms (language reference)](reference/language/special-forms.md)
- [Pattern matching (language reference)](reference/language/pattern-matching.md)
- [Quote and quasiquote (language reference)](reference/language/quote-and-quasiquote.md)

## Agent FFI

- [Agent & FFI reference index](reference/agent/INDEX.md): fans out to:
  - [ffi.md](reference/agent/ffi.md): the `extern`/`:real` declaration syntax, C ABI mapping, AOT linking
  - [capabilities.md](reference/agent/capabilities.md): the capability allow-list policy
  - [http.md](reference/agent/http.md): HTTP client and server
  - [sqlite.md](reference/agent/sqlite.md): embedded SQLite
  - [platform.md](reference/agent/platform.md): precision-safe filesystem metadata and stable file identity
  - [subprocess.md](reference/agent/subprocess.md): process spawning, ownership/cleanup contract
  - [crypto.md](reference/agent/crypto.md): SHA-256, HMAC, random bytes, UUIDv4, base64url
  - [eagle.md](reference/agent/eagle.md): native linear-head training
  - [memory-faculty.md](reference/agent/memory-faculty.md): `core.memory`, `core.memory_store`
  - [platform-utilities.md](reference/agent/platform-utilities.md): regex, globbing, file watching, secrets, terminal/TUI, git
- [Agent FFI (breakdown)](breakdown/AGENT_FFI.md): native HTTP/SQLite/subprocess/fs-watch surfaces and AOT link wiring
- [Eshkol MCP Server Guide (`eshkol-mcp` v3.1.0)](guide/ESHKOL_MCP.md): zero-dependency stdio MCP protocol, 34 tools, 8 live resources, 6 workflow prompts, triad honesty ledger, and helper-command verification map (implementation README: [`tools/mcp/README.md`](../tools/mcp/README.md))
- [Agent Skill & LLM Reference (`llms.txt` / `SKILL.md`)](../site/static/SKILL.md): agent-facing Eshkol skill workflow and [`llms.txt`](../site/static/llms.txt) index

## Language Bindings

- [Bindings reference index](reference/bindings/INDEX.md): fans out to:
  - [python.md](reference/bindings/python.md): `import eshkol`, the `Context.eval`/`derivative`/`gradient` API, and the NumPy capsule lifetime guarantee (audit H1, #458)
- [JavaScript/WASM Bindings](../bindings/javascript/README.md): browser and Node.js WebAssembly runtime bindings

## GPU Acceleration

- [GPU Acceleration (breakdown)](breakdown/GPU_ACCELERATION.md): Metal compute, SF64 software float64, CUDA, cost model dispatch
- [Tensors GPU reference](reference/tensors/gpu.md): honest GPU-dispatch status per builtin
- [XLA Backend (breakdown)](breakdown/XLA_BACKEND.md): tensor runtime operations, GPU dispatch, broadcasting
- [Eshkol on Jetson AGX Xavier](../nix/jetson/README.md): building and running the CUDA GPU backend on NixOS/Jetson

## WebAssembly / Web Platform

- [Web Platform (breakdown)](breakdown/WEB_PLATFORM.md): WASM compilation, DOM/Canvas/event API functions, integer handle system
- [Web Platform tutorial](tutorials/18_WEB_PLATFORM.md)

## Platform / Build

- [Platform program index](platform/README.md): freestanding/kernel/embedded platform program, fans out to program overview, architecture, roadmap alignment, governance, workstreams, milestones, decisions
- [Build-system integration](BUILD_INTEGRATION.md): compiling `.esk` sources from a CMake project (e.g. embedding Eshkol in a larger C/C++ project)
- [Build notes](platform/BUILD_NOTES.md)
- [Release process](platform/RELEASE_PROCESS.md): how a release is verified and published: the release workflow, the readiness gate, the evidence recipe, the release record and what the maintainer does by hand
- [CI lanes](platform/CI_LANES.md): required vs. non-required CI lanes and what each covers
- [Self-hosted runners](platform/SELF_HOSTED_RUNNERS.md): attaching the maintainer's own machines as GitHub Actions runners: label taxonomy, provisioning, registration, why no mesh lane is a required check
- [ICC contract surface](platform/ICC_CONTRACT_SURFACE.md)
- [Compiler assurance executions](platform/COMPILER_ASSURANCE.md): the mutation-dosed closed-enum gate, the public-API linkage gate, and the evidence receipt each run writes
- Windows x86 under KVM: internal runbook, not published
- [Target Support Matrix](platform/TARGET_SUPPORT_MATRIX.md)
- [Architecture documentation index](architecture/README.md): master architecture doc, component architecture, active platform architecture
- [Development documentation index](development/README.md): build from source, running tests, code structure, contribution workflow
- [Subsystem ownership roadmap](development/GABE_KAHAN_ROADMAP.md): the model-I/O subsystem handoff record and its ownership boundaries
- [Docker (breakdown)](breakdown/DOCKER.md): CUDA, Debian, Ubuntu, and XLA Docker images
- [CI/CD Pipelines (breakdown)](breakdown/CI_CD.md): GitHub Actions workflows, build matrix, release artefacts
- [VS Code Extension (breakdown)](breakdown/VSCODE_EXTENSION.md)
- [Developer Tools (breakdown)](breakdown/DEVELOPER_TOOLS.md): LSP server, VSCode extension, `--dump-ir`/`--dump-ast`, package manager
- [Package Manager (breakdown)](breakdown/PACKAGE_MANAGER.md): `eshkol-pkg` CLI, TOML manifest, git-based registry

## Design and Internals

- [Architecture deep-dives index](breakdown/README.md): per-subsystem technical breakdowns (36 subsystem docs plus the index): compiler architecture, type system, memory management, closures, AD, consciousness engine, ML, signal processing, GPU, parallel computing, exact arithmetic, continuations, XLA, bytecode VM, module system, REPL JIT, web platform, package manager, developer tools, and more
- [Components documentation index](components/README.md): component-level implementation pointers (parser, macro expander, type checker, and more)
- [Master Architecture](ESHKOL_V1_ARCHITECTURE.md): comprehensive technical architecture from the full codebase analysis
- [Compiler Architecture (breakdown)](breakdown/COMPILER_ARCHITECTURE.md): modular LLVM backend (61 codegen modules), zero-LLVM HIR, Executable MIR, and JIT system
- [Type System (breakdown)](breakdown/TYPE_SYSTEM.md): four-layer type architecture: runtime tagged values, HoTT gradual/dependent typing, dimensions, and zero-LLVM `Eshkol-Core` HIR
- [Consciousness Engine (breakdown)](breakdown/CONSCIOUSNESS_ENGINE.md): logic programming, active inference, global workspace theory
- [Continuations (breakdown)](breakdown/CONTINUATIONS.md): `call/cc`, `dynamic-wind`, `guard`/`raise`
- [Mutual Tail Calls](design/MUTUAL_TAIL_CALLS.md): proper mutual tail calls (ESH-0102/ESH-0171), AArch64 and beyond
- [Parallel Computing (breakdown)](breakdown/PARALLEL_COMPUTING.md): work-stealing thread pool, per-thread arena isolation
- [`parallel-map` performance analysis](PARALLEL_MAP_PERFORMANCE_ANALYSIS.md): root-cause analysis and AOT fix for real parallelism
- [Compilation Guide (breakdown)](breakdown/COMPILATION_GUIDE.md): LLVM compilation, debugging, troubleshooting
- [Hardening Status](HARDENING.md): per-module hardening audit and mitigation record
- [Self-Differentiating Neural Computer (SDNC)](SDNC.md): v1.2 paper artefact
- [Generated API Reference](api/README.md): Doxygen-comment-derived per-header symbol pages (`scripts/gen_api_docs.py`), fans out via [INDEX.md](api/INDEX.md)
- [AD Staged Kernel Handoff](design/AD_STAGED_KERNEL_HANDOFF.md): compiler work needed for staged dense-tensor training kernels
- [OALR object ABI v2 — migration inventory](design/ABI_V2_MIGRATION_INVENTORY.md): every header site the v2 ABI migration must convert, measured and reproducible, and why the migration cannot be staged one subsystem at a time
- [2026-08-25 architecture and conformity audit resolution](design/AUDIT_2026_08_25_RESOLUTION.md): the conformity table, what each finding resolved to, and which items became tracked build work
- [Flaw-detection capability roadmap](design/FLAW_DETECTION_ROADMAP.md): the detector inventory behind the v1.3.5 and v1.4 assurance work, and the scripts that enforce it
- [Pillar-harness CI inventory](design/PILLAR_CI_INVENTORY.md): which adversarial pillar harnesses run in which CI lane, and which readiness targets are trace-blocked rather than code-blocked
- [ESKM v2 format decision](design/ESKM_V2_FORMAT_DECISION.md): proposed extensible metadata envelope, compatibility rules, and implementation gates
- [ESKM v1 scalar and empty-tensor VM materialization](design/ESKM_V1_VM_MATERIALIZATION.md): the rank-0 / empty-tensor case native model loading materialises and VM model loading does not, and what closing it requires
- [Tensor application shares ordinary callable dispatch](design/TENSOR_APPLY_CALLABLE_DISPATCH.md): how `tensor-apply` was routed onto `codegenClosureCall` and `vm_enter_call`, and the four-engine gate that holds it there
- [Navier-Stokes residual and similarity-profile mechanisation](design/NAVIER_STOKES_RESIDUAL_MECHANIZATION.md): the capability ledger and the gated capabilities planned for the residual/scaling-law computations
- [Navier-Stokes computations: evidence ledger](design/NAVIER_STOKES_EVIDENCE_LEDGER.md): per-step record of what is exact, what is validated by enclosure, and what is analytic-only in the mechanisation design note
- [Incompressible porous media: local velocity expansion, evidence ledger](design/IPM_LOCAL_EXPANSION_LEDGER.md): the companion ledger for the local velocity expansion
- [Certificate evidence architecture](design/certificate-evidence.md): independent certificate replay and witness schema design
- [Eshkol-S device fragment](design/ESHKOL_S_FRAGMENT.md): device-eligible language fragment for StableHLO/XLA lowering
- [XLA classification floor port](XLA_CLASSIFICATION_FLOOR_PORT.md): builtin classification floor for XLA/StableHLO lowering
- [XLA production training](design/XLA_PRODUCTION_TRAINING.md) and [XLA training step](design/XLA_TRAINING_STEP.md): StableHLO/PJRT training architecture and step contracts
- [Moonlab integration design](design/MOONLAB_INTEGRATION.md): quantum simulator FFI and exact adjoint integration
- [Course backbone](COURSE_BACKBONE.md): unified course and curriculum backbone across Eshkol learning materials
- [Stdlib artefact identity](STDLIB_ARTIFACT_IDENTITY.md): content-addressed identity and cache invalidation for precompiled `stdlib.o`
- [Type system integration note (historical, 2026-11-08)](design/TYPE_SYSTEM_INTEGRATION_20261108.md): historical integration record for v1.4/v1.9 type-system convergence

Architecture Decision Records (`docs/design/adr/`): design proposals and decisions, not all yet implemented. The [ADR index](design/adr/README.md) holds the full table (status, date, where each decision is implemented), the numbering rule, the status vocabulary and the registration steps. Every record has exactly one number; the status word on each line summarises the record's own `Status:` line:

- [ADR 0000 — Unified architectural trajectory](design/adr/0000-unified-trajectory.md): Partially implemented
- [ADR 0001 — Concurrent, resident-grade OALR](design/adr/0001-oalr-concurrent-resident.md): Partially implemented
- [ADR 0002 — Dense tensor AD nodes and a staged value-and-grad kernel](design/adr/0002-ad-staged-dense-kernels.md): Partially implemented
- [VM/LLVM parity conformance matrix + modularization notes](design/adr/0003-codegen-vm-parity.md): Superseded
- [ADR 0004 — One quantitative dependent type system for Eshkol](design/adr/0004-type-system-trajectory.md): Partially implemented
- [ADR 0005 — Lambda foundations to resident programs-as-weights](design/adr/0005-lambda-foundations-programs-to-weights.md): Proposed
- [ADR 0006 — Binding-resolved libraries and proper tail invocation](design/adr/0006-language-conformance-modules.md): Partially implemented
- [ADR 0007 — PGO, whole-program optimisation, and staged training throughput](design/adr/0007-performance-pgo-wpo.md): Partially implemented
- [ADR 0008 — One semantic tooling core for Eshkol developer experience](design/adr/0008-dev-experience-tooling.md): Partially implemented
- [ADR 0009 — Native DBSP-style incremental dataflow](design/adr/0009-incremental-dataflow-dbsp.md): Partially implemented: see also [reference/stdlib/dbsp.md](reference/stdlib/dbsp.md) for the implemented subset
- [ADR 0010 — Closed-loop assurance architecture](design/adr/0010-closed-loop-assurance.md): Partially implemented
- [ADR 0011 — Hosted guest collectors over OALR regions](design/adr/0011-guest-collector-adapter.md): Proposed: how a garbage-collected guest language (Python, Common Lisp) is hosted in a region without Eshkol ever tracing; includes a runnable falsifier in [`0011-gc-adapter-falsifier/`](design/adr/0011-gc-adapter-falsifier/)
- [ADR 0012 — Object ABI: discrimination, enforcement, and the staged migration](design/adr/0012-object-abi-staged-migration.md): Partially implemented: how a heap object is discriminated, where the invariant is enforced, and the staged path from the 8-byte v1 header to the 32-byte v2 header; the site inventory it migrates is [`design/ABI_V2_MIGRATION_INVENTORY.md`](design/ABI_V2_MIGRATION_INVENTORY.md)
- [ADR 0013 — One gradual type relation](design/adr/0013-gradual-type-relation.md): Accepted: centralizes static subtyping, gradual consistency, flow evidence, joins, casts, and type presentation
- [ADR 0014 — Release invariant contracts are measured before grading](design/adr/0014-release-invariant-contracts.md): Accepted: release invariants are executable, fail-closed contracts at each boundary, and the release workflow emits the ABI/layout, closed-enum, AD-counter and VM-parity receipts before the architecture grade is taken
- [ADR 0015 — Static callee binding identity](design/adr/0015-static-callee-binding-identity.md): Accepted: makes direct-call aliases depend on the binding storage that still owns them
- [ADR 0016 — Staged dense-tensor reverse-mode AD and `value_and_grad`](design/adr/0016-ad-alt-architect.md): Proposed: the typed static reverse schedule, the companion proposal to ADR 0002 (carried the number 0002 until 2026-09-17)
- [ADR 0017 — Stochastic Binary Lambda Calculus](design/adr/0017-stochastic-binary-lambda-calculus.md): Proposed: `core.sblc`, the self-delimiting binary program grammar, exact rational distribution semantics under a step bound (first slice: [`core.sblc`](reference/stdlib/sblc.md), v1.4.0); carried the number 0011 until 2026-09-17
- [ADR 0018 — Signed-curvature stereographic geometry](design/adr/0018-signed-curvature-stereographic-geometry.md): Accepted: one κ-stereographic chart for all curvature signs, analytic through `K = 0`, and the execution contract it implies (targets v1.4.0); carried the number 0012 until 2026-09-17
- [ADR 0019 — Evergreen documentation architecture](design/adr/0019-evergreen-documentation-architecture.md): Partially implemented
- [ADR 0020 — One store boundary for every container slot](design/adr/0020-container-slot-store-boundary.md): Implemented: a value stored into a vector or tensor slot is always a value of the slot's declared representation.
- [ADR 0021 — One owner for AST string payloads, one spelling for recorded paths](design/adr/0021-ast-string-owner.md): every AST identifier, literal and synthesised name comes from one rooted arena released at teardown; recorded source paths are normalised at one place so no artefact carries a build-host path; sanitizer builds run leak-clean under one policy
- [ADR 0022 — One boundary for each place a value crosses a representation](design/adr/0022-ad-value-boundaries.md): Accepted: a gradient point written as separate scalars is parsed as the vector literal it stands for, and a cons slot is read and written whole, so a derivative carrier survives both
- [ADR 0023 — A dense tensor AD node is read as a tensor through one resolver](design/adr/0023-dense-tensor-node-as-operand.md): Accepted: a matmul result under differentiation is resolved once into a tensor of element-projection nodes, so every tensor and collection consumer accepts it and the reverse sweep reaches it
- [ADR 0024 — One unspecified value](design/adr/0024-unspecified-value.md): Implemented: every form R7RS leaves unspecified evaluates to one value, distinct from the empty list, printed as nothing, shared with the VM
- [ADR 0025 — A complex value carries the derivative of its components](design/adr/0025-complex-values-carry-derivatives.md): Accepted: a derivative with respect to a real parameter passes through every complex operation on both engines; no derivative at the origin raises
- [ADR 0026 — One macro expansion and renaming rule](design/adr/0026-syntax-rules-one-engine-one-renaming-rule.md): hygienic lexical binding and consistent source names
- [ADR 0027 — Recursive Taylor level carrier](design/adr/0027-recursive-taylor-level-carrier.md): nested differentiation carries enclosing levels in its coefficients
- [ADR 0028 — One number syntax recognizer](design/adr/0028-one-number-syntax-recognizer.md): program literals and datum readers share the R7RS grammar
- [ADR 0029 — Browser VM WebGPU dispatch](design/adr/0029-browser-vm-webgpu-dispatch.md): browser tensor operations use the shared GPU dispatch seam
- [ADR 0044 — Refinement types with a built-in decision procedure](design/adr/0044-refinement-types.md): `(Refine T phi)` verified via built-in DPLL(T)/simplex/Omega solver and optional z3
- [ADR 0049 — Neuro-symbolic bridge](design/adr/0049-neuro-symbolic-bridge.md): v1.5.0 item map, LSTM/GRU, stop-gradient and estimators, HNSW/BPE/sparse substrate, Noesis upstreaming proposal
- [ADR 0053 — Platform layer](design/adr/0053-platform-layer.md): cross-platform windowing, events, real-time audio, MIDI, Vulkan compute, and embedded targets
- [ADR 0060 — One program-entry rule and Eshkol-owned physical names](design/adr/0060-program-entry-and-physical-names.md): Proposed: one entry-plan decision shared by every engine, and one physical-name facility so an Eshkol binding's object name can never collide with a C or runtime symbol (implements ADR 0006 section 5)
- [ADR 0061 — Eshkol Verificatum](design/adr/0061-eshkol-verificatum.md): independent proof checking and verified refinement
- [ADR 0065 — Native observation and execution evidence](design/adr/0065-native-observation.md): proposed execution identities, capture modes and independent replay
- [ADR 0066 — `Eshkol-Core` Sequent/DiLL/2LTT HIR](design/adr/0066-eshkol-core-sequent-dill-hir.md): polarized quantitative sequent IR, differential proof nets, and post-Cubical 2LTT HoTT
- [ADR 0067 — Executable MIR, LLVM Independence, and Lisp Unification](design/adr/0067-executable-mir-llvm-independence-and-lisp-unification.md): backend-independent executable MIR, zero-LLVM C11/VM lowering, and ecosystem bridge

## Testing and Quality Gates

- [Writing documentation](DOCUMENTATION.md): page kinds, front matter, evergreen wording, facts rendered from sources, executed examples and every documentation gate
- [Public Benchmarks reference index](reference/benchmarks/INDEX.md): reproducible, one-command benchmark suite on the four axes Eshkol claims superiority (exact-AD cost curves, Ozaki-II CRT GEMM, flat-RSS, differentiable quantum kernels); see [`bench/README.md`](../bench/README.md) for the full reproduction guide and [`bench/reference-run/results.md`](../bench/reference-run/results.md) for the published reference run
- [Testing & Adversarial Harnesses](TESTING.md): SICP gate plus the adversarial harnesses and how to run them
- [Test Coverage](TEST_COVERAGE.md): v1.4.1-connection release gates: <!-- release-record:ctest -->CTest **1,936/1,936**<!-- /release-record -->, <!-- release-record:vm-parity -->VM parity differential **520/520**<!-- /release-record -->
- [BLC Evaluation Benchmarks](../benchmarks/blc_eval.md): Binary Lambda Calculus benchmark results across native and VM engines
- [Lean 4 Mutation Proofs](../proofs/lean/mutation/README.md): formal Lean 4 proofs for mutation and memory safety invariants
- [Depth-coverage matrix](DEPTH_COVERAGE_MATRIX.md): whole-language depth-parametric testing (pillar P6 auditor)

Adversarial-campaign pillar harnesses (`tests/`):

- [P1 Differential execution](../tests/differential/README.md)
- [P2 Edge matrix](../tests/edge_matrix/README.md) ([feature axes](../tests/edge_matrix/FEATURES.md))
- [P3 AD composition oracle](../tests/ad_oracle/README.md)
- [P5 VM parity ratchet](../tests/vm_parity/README.md)
- [P6a Depth-parametric AD oracle](../tests/ad_depth/README.md)
- [P7 Sanitizer/libFuzzer harnesses](../tests/fuzz/README.md)
- [P7c Metamorphic/property oracle](../tests/metamorphic/README.md)
- [P3b AD adversarial harness](../tests/ad_adversarial/README.md) (and its [findings notes](../tests/ad_adversarial/found/NOTES.md))
- [P2b Escape matrix](../tests/escape_matrix/README.md) (and its [found reproducers](../tests/escape_matrix/found/README.md))
- [P7b Generative differential](../tests/generative-diff/README.md)
- [Edge coverage (v1.3.4 wave)](../tests/edge_coverage_v134/README.md)
- [guard/raise coverage](../tests/error_handling/guard_coverage/README.md)
- [Tail calls in guard tail context](../tests/tco/guard_tail_context/README.md)
- [qLLM oracle gate](../tests/qllm_oracle/README.md)
- [Mathematics acceptance battery](../tests/math_acceptance/README.md)
- [Stress tests](../tests/stress/README.md)

Engineering reports (`docs/reports/`): see the [reports directory index](reports/README.md) for scope; individual reports:

- [SICP-Completeness Report](reports/SICP_COMPLETENESS_REPORT.md): release gate: 100% of the SICP book, executable (88/88 probes)
- [nLab Conformance](reports/NLAB_CONFORMANCE.md): claims quoted from nLab pages decided exactly on the mathematics libraries: 132 claims on 50 pages computed in JIT and AOT, 9 further claims listed with what each needs
- [Formal cross-checks](reference/math/formal-crosschecks.md): the general theorems behind the central nLab conformance claims, machine-checked in Agda and Rocq and paired with the instances Eshkol computes
- [Documentation claims ranked by verification status](reports/DOC_TRUTH_RANKING.md): the doc-truth ratchet: every `docs/` claim ICC can type, ranked per document, with the per-document quota (phase 1, report-only)
- [Reference-Implementation Differential Report](reports/REFERENCE_DIFFERENTIAL_REPORT.md): external R7RS ground-truth conformance oracle (P7a): 34/34 AGREE against chibi-scheme 0.12.0
- [Generative Multi-Oracle Differential Report](reports/GENERATIVE_DIFFERENTIAL_REPORT.md): generated closed R7RS-small program family cross-checked against every installed reference implementation (P7c)
- [Sanitizer Fuzz Report](reports/SANITIZER_FUZZ_REPORT.md)
- [Metamorphic Report](reports/METAMORPHIC_REPORT.md): P7c property-style harness results
- [Sweep Gate Report](reports/SWEEP_GATE_REPORT.md): full gate matrix re-verification
- [AD Depth Report](reports/AD_DEPTH_REPORT.md): P6a depth-parametric AD oracle results
- [Recursion Depth Report](reports/RECURSION_DEPTH_REPORT.md): P6b recursion/control depth sweep
- [Nesting Depth Report](reports/NESTING_DEPTH_REPORT.md): P6c syntax/data nesting-depth sweep
- [Numeric Depth Report](reports/NUMERIC_DEPTH_REPORT.md): P6d numeric-tower depth/scale sweep
- [Metaprogramming Depth Report](reports/METAPROG_DEPTH_REPORT.md): P6e metaprogramming + module depth sweep
- [Tensor/Collection Depth Report](reports/TENSOR_COLLECTION_DEPTH_REPORT.md): P6f tensor/collection/string depth sweep
- [ICC Complete Review (2026-07-01)](reports/ESHKOL_ICC_COMPLETE_REVIEW_2026-07-01.md): full ICC-led campaign review
- [Parser continuation stack](reports/PARSER_EXPLICIT_STACK_20260908.md): how recursive descent became an explicit continuation stack, and what each suspension point cost
- [Native compilation on an actual 8 MiB stack](reports/PARSER_JIT_STACK_20260908.md): the 16,000-level JIT and AOT measurement under a fixed process stack limit
- [Continuation operands and synchronous LLVM emission](reports/CONTINUATION_IR_OPERANDS_20260908.md): why `await_suspend` only records a child and `final_suspend` only suspends
- [AST and callable routing consolidation](reports/AST_ROUTING_CONSOLIDATION.md): the single exhaustive operation dispatcher and the single callable dispatcher, and the assurance findings that drove them
- [Certificate Lean 4 check report](reports/CERTIFICATE_LEAN_CHECK.md): independent Lean 4 verification of emitted mathematical certificates
- [Math transcript cross-check report](reports/MATH_TRANSCRIPT_CROSSCHECK_REPORT.md): cross-engine certified transcript verification
- [Unicode F7 casefold report (historical, 2026-11-27)](reports/UNICODE_F7_CASEFOLD_20261127.md): Unicode full case-folding verification report

## Vision and Roadmap

- [ROADMAP](../ROADMAP.md): canonical, time-ordered release plan
- [Release Ladder (v1.3.6 through v2.0)](RELEASE_LADDER.md): reconciled release order, acceptance gates, and Open Mathematical Type System milestones
- [v1.4 Branch Portfolio (historical audit)](V14_BRANCH_PORTFOLIO.md): indexed historical audit of 19 v1.4 branch candidates and admission gates
- [Supremacy Roadmap Strategy (2026-12-28)](strategy/2026-12-28-supremacy-roadmap/README.md): long-horizon strategic positioning and compiler supremacy roadmap
- [Roadmap (breakdown, short form)](breakdown/ROADMAP.md): summary surfaced from the breakdown set
- [Compiler Roadmap](COMPILER_ROADMAP.md)
- [Vision documentation index](vision/README.md): architectural baseline and mission, fans out to:
  - [Purpose and Vision](vision/PURPOSE_AND_VISION.md)
  - [AI Focus](vision/AI_FOCUS.md)
  - [Scientific Computing](vision/SCIENTIFIC_COMPUTING.md)
  - [Technical White Paper](vision/TECHNICAL_WHITE_PAPER.md)
  - [Technical White Paper Addendum](vision/ADDENDUM_TECHNICAL_WHITE_PAPER_V1.md)
  - [Differentiation Analysis](vision/DIFFERENTIATION_ANALYSIS.md): comparison with Scheme, Julia, Python/JAX
  - [Future Roadmap (vision view)](vision/FUTURE_ROADMAP.md): long-horizon, capability-grouped roadmap
- [Noesis Trajectory](NOESIS_TRAJECTORY.md): trajectory notes for the Noesis integration effort
- [Multimedia System Architecture](future/MULTIMEDIA_SYSTEM_ARCHITECTURE.md): forward-looking design
- [Neuro-Symbolic Complete Architecture](future/NEURO_SYMBOLIC_COMPLETE_ARCHITECTURE.md): forward-looking design for bidirectional neural/symbolic integration
- [V1.1 Scope](V1.1_SCOPE.md)

## Press / Outreach

- [Description Copy](../press/ESHKOL_DESCRIPTION_COPY.md)
- [Press Information Sheet](../press/ESHKOL_PRESS_INFORMATION_SHEET.md)

## Internal / Process

These documents are written for maintainers and cross-project collaborators
rather than end users. They are kept in the repository for traceability but
are not part of the primary documentation path.

- Release Readiness Report — internal runbook, not published
- Eshkol V1 Language Reference (internal) — internal runbook, not published
- [Security Policy](../SECURITY.md): vulnerability disclosure policy and supported release lines
- [Third-party notices](../THIRD_PARTY_NOTICES.md): the licences of every vendored and fetched dependency
- [icc_extras tooling](../tools/icc_extras/README.md): Eshkol-specific tooling on top of `infinite_context_coder`
- [LLVM verifier coverage audit](../tools/icc_extras/verifier_coverage.md)

## Development Tooling

- [Contributing Guide](../CONTRIBUTING.md): architecture overview and development workflow
- [Test Coverage](TEST_COVERAGE.md)
- [Benchmarking (breakdown)](breakdown/BENCHMARKING.md): matrix multiplication, activations, convolution, GPU vs CPU

## Historical / Superseded

<details>
<summary>Dated planning notes, resolved bug-investigation handoffs, and cross-project
correspondence. Kept for traceability; superseded by the current documents linked
above or by closed issues/PRs referenced inline. Click to expand.</summary>

- [v1.3 -> v1.5 Dependency Plan (2026-06-28)](V1_3_TO_V1_5_DEPENDENCY_PLAN_2026-06-28.md) — superseded by the canonical [ROADMAP.md](../ROADMAP.md)
- Eshkol Language Update Brief (2026-06-17) — one-time modernization request memo, since actioned; internal runbook, not published
- [AD nested-reuse root cause (2026-06-26)](reports/AD_NESTED_REUSE_ROOTCAUSE_2026-06-26.md) — superseded by the shipped fix; see [AD reference](reference/ad/INDEX.md) for current behaviour
- [Eshkol -> Noesis: nested-AD report (2026-06-26)](reports/ESHKOL_TO_NOESIS_nested_ad_2026-06-26.md)
- [Eshkol -> Noesis: nested-AD, root cause pinpointed (update, 2026-06-26)](reports/ESHKOL_TO_NOESIS_nested_ad_update_2026-06-26.md)
- [Eshkol -> Noesis: nested-AD, FIXED and verified (2026-06-26)](reports/ESHKOL_TO_NOESIS_nested_ad_FIXED_2026-06-26.md) — resolution of the thread above
- [Noesis -> Eshkol: higher-order/nested AD (2026-06-26)](reports/NOESIS_TO_ESHKOL_nested_ad_2026-06-26.md)
- [Noesis -> Eshkol: static-lib getenv report (2026-06-26, SUPERSEDED)](reports/NOESIS_TO_ESHKOL_static_getenv_2026-06-26_SUPERSEDED.md) — explicitly marked superseded by the note below
- [Eshkol -> Noesis: getenv-returns-#f, RESOLVED (2026-06-26)](reports/ESHKOL_TO_NOESIS_static_getenv_RESOLVED_2026-06-26.md) — root cause was the capability policy, not a regression
- [Noesis -> Eshkol: capability-gated getenv, CORRECTED (2026-06-26)](reports/NOESIS_TO_ESHKOL_capability_env_2026-06-26.md) — final correction in the thread above

Note: `notes/release-hygiene-2026-07-07/noesis-notes/` contains cross-project
scratch notes exchanged during the 2026-07-07 release-hygiene pass. That
directory is listed in `.gitignore` (`notes/`) and is not tracked in the
repository, so it is intentionally not linked here — those files exist only
in local working copies, not in the committed tree.

</details>

---

This index links every document tracked under `docs/`, plus the adjacent `examples/`, `tests/`, `tools/icc_extras/`, `press/`, and `nix/jetson/` documentation. If a page is unreachable from here, that is a bug in this index. Open an issue or fix it directly.
