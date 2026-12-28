---
kind: project
status: current
owner-area: project
since: v1.4.1-connection
sources:
  - ROADMAP.md
  - RELEASE_NOTES.md
  - docs/strategy/2026-12-28-supremacy-roadmap/tasks.jsonl
---

# ESHKOL: the path to technical supremacy

**Engineering strategy, release reconciliation, competitive reconnaissance, and execution charter** | 28 December 2026 UTC | Direct owner request; internal decision document. Not a marketing claim or a certification of unrun hardware tests.

## Executive verdict: win the language, win the backend, win the application

Eshkol should not become another Python tensor wrapper. Its most important opportunity is a mathematical systems language in which exact algebra, high-order differentiation, symbolic search, probabilistic reasoning, tensor programs, resource-aware systems programming, and quantum/classical computation are interoperable within a single execution and evidence contract. JAX and PyTorch should become benchmarks and interchangeable targets, not the definitions of what Eshkol can do. Eshkol already has meaningful implementation substrate for that vision. The right near-term goal is to make its strengths measurable at application scale, then use the same compiler representation and device ABI to remove the genuine performance compromises.

Grok's transcript conflated two different questions. The user was demonstrating an interpretation of XES's model in a few dozen lines with no imported ML framework. That is a language expressiveness demonstration; criticising it for not being an industrial-scale pretrained model misses the comparison. Equally, a future release called `v1.4.5-accelerate` is explicitly future tense. We should accept the ambition and engineer against the prospective release contract. We do not need to assert that an unfinished device gate is already closed. What matters is whether the planned architecture and exact experiments can deliver it.

There is no meaningful theorem that any general system will be strictly better on every machine, input, and metric: two systems issuing the same vendor GEMM can encounter the same physical bandwidth/compute limit; accurate exact arithmetic can take more resources than rounded arithmetic; launch latency and throughput trade off with batching; compilation and runtime optimizations have competing costs. **Zero compromises** should therefore mean zero undisclosed fallbacks, zero semantic regressions, zero unsupported claims in the public comparison, zero untracked gaps, and deliberate superiority targets for every workload class. A tie with the same optimized backend is a technical success only in the parity lane; it is not a speed win. A losing cell is an engineering task, not a result to suppress. This makes the program significantly harder to discredit than a blanket promise.

My recommended order: (1) close release truth and engine parity; (2) prove the device and MIR/ABI interfaces without coupling the schedules; (3) use existing optimized backends rather than reimplementing their mature kernels initially; (4) own the semantic transformations, memory/effect contracts, differentiation and scientific domains that make Eshkol distinct; (5) own optimized kernels only where matched traces identify a real bottleneck; (6) finish all the data, training, evaluation, serving and deployment paths, including interoperability rather than forcing users to rewrite assets. The flagship must be a real executable scientific/AI workflow that crosses these layers. The proposed 16-week campaign targets decisive scoped wins and a serious accelerator release candidate, conditional on hardware and staffing; it does not promise to replace all libraries in four months.

**Decisions for the team:** retain both the optimized LLVM lane and the new LLVM-optional MIR architecture; explicitly separate CPU plugin from real device receipts; replace the benchmark harness's weak parity and timing assumptions before public comparisons; use the 1.4.x release ladder as hard publication precedence, not as a serial engineering work queue; preserve the logic, symbolic, geometric, verified, and educational programs rather than deferring them to imitate Python. The detailed task ledger later in this report is agent-ingestible, with each dependency and acceptance falsifier. No local edits, model training, GPU reservations, purchases, or public claims were executed here.

## 1. Evidence audit: what is actually on the desktop and what is published

In the owner-authorized inspection, the locally indexed checkout represented an older source state than the public candidate. The locally cached public reference matched the independently verified public HEAD `967f923051a28e10305dba38d93c863820f30332`. I inspected the canonical roadmap, compiler roadmap, release ladder, future/breakdown views, Noesis trajectory, platform alignment, ADR-0000, ADR-0066 and ADR-0067, current benchmark harness, XLA stage script, relevant source/test inventory and release notes. I also checked the relevant locally recorded ABI and accelerator campaign status. No user computer tests or local writes were performed. Local candidate branches exist and contain narrower implementation campaigns; ancestry alone is not proof of admission, since squashes may carry equivalent content. No private branch source or local hashes are bundled: decision-relevant checks are included, while detailed source identities come from the public immutable revision.

### 1.1 Official publication vs qualification vs plans

- **Published:** immutable [v1.4.0-connection release](https://github.com/tsotchke/eshkol/releases/tag/v1.4.0-connection), `c0a9b99338d44a995c0a310c2e44880a582fbd64`, December 16 at 21:48:25 UTC ([API](https://api.github.com/repos/tsotchke/eshkol/releases/tags/v1.4.0-connection)). 15 prebuilt platform/variant SDK archives plus SHA file, not 16 binaries. Publisher release notes report Linux 1,794/1,794 CTests and 520/520 VM differential with zero waivers. This is not a fresh test reproduction in this report. Separate inventory count 1,007 parity rows is distinct. The [release workflow](https://github.com/tsotchke/eshkol/actions/runs/49788586021) shows publication/build/readiness succeeded; overall red came from downstream Homebrew formula update, not a failed archive publication. [Separate exact-tag CI](https://github.com/tsotchke/eshkol/actions/runs/49788654237) was not all green (WASM execute-diff and macOS ARM64 bounded-stack job failures, cancellations); do not conceal those nor invalidate the published archive on that basis. Dedicated [GPU gate](https://github.com/tsotchke/eshkol/actions/runs/49788658758) passed a job requiring actual GPU execution, not a proof of every GPU or accelerator training path.

- **Candidate:** [release record at public HEAD](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/tests/coverage/release_record.json) identifies `v1.4.1-connection` (historical ladder calls this ABI release), Dec23 PREPARED FOR PUBLICATION, 1,906 CTests and 520 differential, while [release notes](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/RELEASE_NOTES.md) claim 1,904 and 520. No public tag at observation. The source includes ABI stages 0–6 default/rollback, cold embedding consumer and wasm geometry work, differentiated behavior fixes and tests. Check exact candidate registered and executed tests, not averages. Compiler docs say ABI gate 2/2; older roadmap tally 2/14 architecture stages was historically dated and must not be reused as current. Some current exact-head CI jobs had no final conclusion at observation; [Verificatum replay](https://github.com/tsotchke/eshkol/actions/runs/52193309327) failed a proof-replay step (not evidence the theorem is false). Qualify and bind the full candidate to its own artifact hashes before saying released.

- **Prospective:** full `.1` ABI → `.2` correctness → `.3` exact/certified numerics → `.4` portable execution/recovery → `.5` accelerator. [Canonical roadmap](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/ROADMAP.md), [release ladder](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/RELEASE_LADDER.md), [compiler roadmap](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/COMPILER_ROADMAP.md). Some summaries still omit `.2/.3/.4`, label December 4 shipped, or say December 11 RC; treat dated snapshots as history, not current release truth. `.5` and `1.5.0` old targets conflict: rebaseline together; preserve publication sequence, run workstreams concurrently. Current documentation's checkboxes often describe built-ahead features without proving frozen package acceptance; the correct disposition is `implemented/documented`, then `qualified` on precise grid cells. No basis for marking all remaining ABI stages missing; no basis to mark accelerating whole ML ecosystem done.

### 1.2 Architectural conclusion from ADR-0066/0067

[ADR-0066](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/design/adr/0066-eshkol-core-sequent-dill-hir.md) sets a polarized quantitative/sequent HIR, 2LTT/QTT/evidence, differential proof-net and erasure/Fortran interop direction. The newer **[ADR-0067](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/design/adr/0067-executable-mir-llvm-independence-and-lisp-unification.md)** is accepted on December 27 as the post-v1.4.1 architectural program. It explicitly puts the production HIR/MIR convergence first, distinguishes release-critical executable core from quantitative/differential compilation and mathematical foundations, and adds optional managed allocation alongside the existing deterministic domains. Do not invent a parallel architecture that competes with this. There is no reason to wait until v2.0 to demonstrate working differentiable programs, but it would be a mistake to promise a fully verified production compiler just because a proof-oriented IR and a Lean corpus exist.

The winning stack is: single binding-resolved source frontend → typed semantic HIR (effects, shape, alias and proof obligations) → executable verified MIR (explicit calls/returns/control/ownership/AD transform boundary) → hosted portable VM/WASM, C11 AOT, fast baseline JIT, optional optimizing LLVM plugin, and accelerator regions. Same API crosses host/device through versioned tensor and execution ABI. Keep published engines continuously runnable while MIR replaces their frontend routes. Never make high-order type theory block a clean portable build. Backend neutrality does not mean every primitive runs on GPU; distinguish `native_device`, `native_host`, `host_with_device_region`, external delegate, and `explicit_refusal`. A dynamic host program triggering a device tensor kernel is useful; it must not be called a fully device-resident operation.

The architectural program already names phases 0–11: production ESKB and elimination of silent fallbacks; LLVM-free hosted platform including Windows; executable MIR + universal ABI; a single frontend; C11 AOT; logical-frame interactive runtime and tooling; quickened VM/copy-and-patch + optional optimized LLVM; opt-in managed memory; Common Lisp; Clojure; broader Racket; selective native optimization. Preserve this precise order inside the workstream. Preserve all six existing roadmap W streams: resident DBSP (W1), assurance (W2), performance (W3), codebase health (W4), interop/adoption (W5), distributed (W6). Add explicit comparative benchmark contracts rather than a seventh competing compiler.

### 1.3 What is already strong, and how to avoid overclaiming it

Native forward/reverse/symbolic AD, higher-order Taylor and nested carrier work, exact scalar/rational/algebraic functionality, tensor dispatch and geometry, linear/resource-aware control, first-class functional code, VM/WASM, compilation and SDK work, networking/concurrency, DBSP and logic libraries, quantum/simulation interfaces, proof/certificate machinery: all exist as substantial documented or source-backed capabilities on the appropriate release/candidate. The *combination* is the differentiator. The [tagged AD architecture](https://github.com/tsotchke/eshkol/blob/c0a9b99338d44a995c0a310c2e44880a582fbd64/docs/reference/ad/architecture.md) and [nested depth tests](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/tests/ad/nested_depth_matrix_test.esk) demonstrate meaningful existing work; exact Taylor reference tests are narrower than every transcendental or kernel. Separate 395 reported Lean mathematics results (toolchain scope), Verificatum's restricted export/replay profile ([verification scope](https://github.com/tsotchke/eshkol/blob/c0a9b99338d44a995c0a310c2e44880a582fbd64/verification/README.md)), and full semantic preservation of production code. The latter is a proof obligation, not inferred from test count. Attach a ledger for actual operator × shape × dtype × mode × engine × device and portable build capabilities, including explicit refusal and unsupported cells. Avoid saying JAX lacks forward AD or Julia lacks AD, and replace broad memory-safety or deterministic-latency checkmarks with a checked subset and measured scope. That is not weakening Eshkol: it is a comparison that competitors cannot dismiss as inaccurate.

## 2. The four proof levels of supremacy

First, **language adequacy**: write the same algorithm, composition, effect/proof contract, model and optimizer in Eshkol vs the strongest reasonable equivalents. Count lines and bytes, but also count AST constructs, imports, external dependencies, custom derivative implementations, vectorization rewrites, shape specializations, unsafe casts, bridge code, proof obligations and manual lifetime management. Do not count library implementation lines on one side and not the other. Publish matched minimal examples and matched production versions. The source-only win is possible today and distinct from device performance.

Second, **compiler and kernel parity**: hold semantics and backend fixed. Compare native CPU paths against optimized C/Fortran/Julia/NumPy BLAS with equal precision and algorithm; compare same GPU/TPU plugin and model HLO under JAX/PyTorch-XLA/Eshkol. If identical StableHLO produces equal performance, the front end can still win in code, compile time, memory or portability but cannot be credited with kernel speedup. Native CUDA/Metal/ROCm kernel work competes against the strongest actual optimized target, not Python eager. Report target plugins separately. Performance roofs (FLOP/s, DRAM bytes, occupancy, launch cost, network) tell us where to own a kernel and where delegation is enough.

Third, **system outcomes**: identical model architecture and checkpoint/data/optimizer, same numerical quality target, hold hardware precision/feature flags constant. Measure time-to-quality, memory/cost/energy, useful examples/tokens/s, checkpoint recovery and scaling; separate load/start/compile and warm. Inference serving compares against vLLM/SGLang and backend-native compiled paths at same latency SLO, prompt/output mix and quality. A faster different model or compressed approximation is a distinct end-to-end treatment, not compiler speedup. Record actual executed runtime lane, model artifact identity, unsupported cells and failed trials. Non-inferiority is not a win; report both paired confidence interval and threshold.

Fourth, **new classes of useful programs**: exact arithmetic with differentiable closures; checked geometry and quantum workflows; differentiable inference through symbolic search and incremental state with declared estimators; typed/proof-backed numerical computation; bounded resident applications with native networking and structured concurrency; portable, native or browser scientific applications. Compare strongest alternatives including Julia+Reactant, SymPy+SciPy, Enzyme, Futhark, Lean/NumLeanAD, solver libraries and workflow glue, not just raw JAX/PyTorch. “Impossible” is too broad for general-purpose Turing-complete systems. A reliable statement is that a specified composition is unsupported under a particular transform/backend contract, or requires manual differentiation, a separate runtime, translation or substantial scaffolding; show the equivalent attempted alternative and its cost. Track actual adoption by third-party successful trials and reuse, not stars.

### Comparison axes and minimum success bar (proposals)

- Correctness: 100% of required declared semantic and valid-input oracle cases pass; every unsupported or invalid case explicitly refused or correctly handled. No silent incorrect outputs/fallback; mandatory release-cell skips cannot pass. Separate exact integer/rational equality from well-conditioned FP tolerance and rigorous interval enclosure. No silent type demotion.
- AD: depth and order 1,2,4,8,12,16,32,64,128 where contract admits, mixed modes, closure lifetime, broadcast/reduction/complex/implicit derivative and effects. Measure coefficients, operation count, peak tape/residual bytes, energy/time. Pure exact arithmetic and hardware floating math are separate lanes.
- Code and developer productivity: same spec and optional native vs delegate lane; AST nodes, handwritten derivative/lowering rules, edits to accommodate new mathematical law, source bytes, dependencies, setup and correctness-debug time. Target median at least 30% smaller task burden on selected workloads (not universal); no comparison based merely on no import line. External user can reproduce without help in ≤20 minutes for small lab.
- Cold and interactive: package size, time from clean environment to first validated output, compile/lower/init/transfers separately, warm cached p50/p95/p99, process RSS, compiler peak RSS, disk cache, codegen size. Aim >2× cold or interactive improvement on chosen native/portable tasks where counterpart has meaningful start cost. Keep optimized fallback available and explicit.
- Dense/sparse kernels: noise-bounded latency, useful FLOP/s and bandwidth at shapes/strides/precision declared; initially no more than 5% designated optimized-baseline regression per hardware class if within CI, target wins ≥10% with paired CI excluding parity. Vendor kernel floor from identical library. Not an absolute metric across every size.
- Training: fixed initial weights, data order, global batch/context, optimizer schedule, exact/tolerant quality target; compare wall time and cost to quality, raw tokens/s separately, memory, checkpoint time and successful restart. Goal ≥10% time-to-quality or ≥20% memory improvement on chosen workload without accuracy penalty, proposed not achieved.
- Serving: measured max goodput at declared SLO and identical quality; p50/95/99 TTFT (time to first token), TPOT (time per output token), output/input token rate, request failure and cancellation recovery; target ≥20% goodput or cost advantage on one representative lane, not all. Separate batch-1 latency, long context and concurrency saturation.
- Distributed: same fixed global batch vs weak-scaling separate; baseline efficiency T₁/(N·T_N) for time, only if single-device workload fits; otherwise smallest fitting baseline and explicitly generalize. Existing W6 85% at eight devices is north-star; proposed staged first gate ≥75% on preregistered intra-node workload and no >10% regression against tuned baseline, then tighten to roadmap 85%. Exact and fast reduction modes separately. No guarantee on arbitrary heterogeneous mesh.
- Scientific: work–precision curves and derivative accuracy, solver failures, physical invariants, error bounds and proof checking, not just one RK step. Compare SciML, SciPy, JAX/torch differentiable solvers under same method/tolerance and quality. Target executable mathematically validated workflow in fewer glue layers with no loss of correct behavior.
- Portability: Linux/macOS/Windows, x86/ARM, browser WASM, native C SDK, optional CPU/GPU/TPU on supported actual physical devices. Support matrix by dtype/mode; cold consumers and offline install (where license/distribution permits) and transparent resource usage. No claim that unsupported hardware is slower.
- Reliability: same workloads with fault injection, exception/unwind/resume, cold reinstall, out-of-order operations; bit equality when declared, tolerance/quality otherwise. Receipt with exact config/revision/input. Security and privacy policy boundaries not implied by TLS or high-quality compression.
- Composability and assurance: certificate refuses false statements; compiler checks source/effect/ownership constraints; proof scopes explicit, replay on independent implementation, test compiler semantics and false witness controls. No theorem count is a general correctness or performance claim.

## 3. Immediate corrections to our own benchmarking and device evidence

This is where the current engineering plan can gain credibility fastest. I compared the actual public source at the latest exact commit with its locally cached counterpart. [competitive_suite.py](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/benchmarks/competitive_suite.py) is a genuine useful starting point; its description and implemented coverage are not yet the same as a comprehensive JAX/PyTorch comparison. Specific corrections:

1. The Eshkol matmul timed loop includes `tensor-sum(matmul A B)` every iteration; NumPy and PyTorch time the matmul then evaluate the checksum outside. This can disadvantage Eshkol. Fix all lanes to consume the identical observable work; run both matmul-only with independently verified output consumption and matmul+sum end-to-end. Record item shape, actual backend, and equal synchronisation. Compare full arrays, element spot tests and independent norm error, not only equal sum (incorrect permutations/cancellation can retain sum). Prevent compiler constant-folding/hoisting benchmark work with varying pinned inputs or legal black-box consumption, not disabling optimization only for one competitor.

2. Julia generates different `%17` patterned matrices rather than the common `%97` inputs and does not report parity here; match literal bytes, ensure row/column memory layout accounting, BLAS threads and same result. Eshkol default vs CPU-pinned flags are distinct lanes, not infer actual device from flags. Run device receipts; CPU timers must synchronize asynchronous producer. The current reported result has no same-method JAX run; optional frameworks not imported are not automatically unavailable. Explicit import/version/compile/execute probes and status categories.

3. Nested scalar derivative timings scale different loop counts and use eager torch by design. Compare Eshkol native AOT/JIT/VM and JAX eager/JIT/Jet, PyTorch eager/torch.func/compiled where possible, and optimized Julia/Enzyme exact or inexact counterparts. Distinguish per-process overhead from inner loop; vary x values to avoid constant-folding. Make fair arithmetic/output conventions: exact rational vs exact rationals, AD chain rule not numerical derivative quality by assumption, tensor shape and seed aligned. Use the same number of warm iterations or statistically stable duration, report both throughput and p95. Include cold package/toolchain time.

4. [Fortran benchmark figures](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/benchmarks/fortran_vs_eshkol/RESULTS.md) report in-place DAXPY 12.69ms vs 15.21ms, immutable 55.0ms, DGEMM 3.0ms vs 35.82ms on M2 Ultra. The [actual harness](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/benchmarks/fortran_vs_eshkol/run_bench.sh) invokes the in-place view path via C/Clang and SDK; large DGEMM comparison uses accelerated BLAS vs Fortran MATMUL, not identical BLAS. These are useful published results, not independently replayed or general language proof. Important opportunity: immutable case is the one to attack with legal buffer reuse/alias analysis and fused AXPY; use both same library and idiomatic semantic-equivalent lanes. Preserve non-alias proof (disjointness of entire accessed ranges, not pointer inequality), source-observable sharing, derivative correctness and lifetime. Show zero copy only when actually verified.

5. The [XLA gate script](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/scripts/run_xla_gate.sh) now exists, so historical “script absent” text is stale. Current producer largely covers S0–S1. It can return success on inventory-only and on a missing XLA-enabled build; absence of plugin is SKIP while final PASS can still print. Further, matching exact CTest regex without `--no-tests=error` can return success on no tests (per [CTest manual](https://cmake.org/cmake/help/latest/manual/ctest.1.html#cmdoption-ctest-no-tests)). The current CMake loader registration includes named individual scenarios while the script filters executable name; check generated CTest names before anything else. This is a source-level risk, not a newly executed bypass. Some XLA tests build an executable without evident registration in the inspected CMake unit; resolve whole generated test inventory. Existing C++ and fixture files for gradient/geometric parity, region execution, checkpoints and sharding are real assets. Reconcile source/test presence, test registration, execution, hardware identification, and acceptance. Required tests: expected exact test roster, executed count, nonSKIP result, actual PJRT platform/device ID, executed module output reference, plugin/runtime versions, fallback=0 in require-device lane. Test missing device/plugin, invalid module, wrong output, incompatible checkpoint, stale artifact and failure injection. A signed log without actual independent comparison is not enough.

6. The checked current-source XLA reference result is **host reference generation only**, six references/no missing references, explicitly not device evidence. The historical accelerator branch has high-value S2–S9 candidate work with production restore and sharded/atomic recovery unresolved in its dated record; portfolio admission must compare current source paths plus exact gates rather than merge the old branch wholesale. The canonical roadmap names S0–S8, historical implementation harnesses S0–S9. Don't confuse stage numbering; establish stable feature gate IDs tied to both naming systems. The roadmap also speaks of whole-language programs via numeric regions; device eligibility plus host semantics is the meaningful contract, not forcing arbitrary I/O or exact bignums into StableHLO.

## 4. JAX, OpenXLA and the accelerator plan (build on them, then go beyond)

Public anchor: [JAX 0.12.2](https://docs.jax.dev/en/latest/changelog.html), Dec21; match actual jaxlib, plugin and XLA commit. JAX already composes jit/grad/JVP/VJP/vmap, checkpointing, higher-order transforms and experimental [Jet Taylor mode](https://docs.jax.dev/en/latest/jax.experimental.jet.html). [Control flow](https://docs.jax.dev/en/latest/201/control-flow.html): eager Python is not the same as staged trace; data-dependent staged branches use structured operators, while_loop forward mode supported but reverse restricted by memory bounds; scan supports both. [Shape polymorphism](https://docs.jax.dev/en/latest/export/shape_poly.html) allows symbolic trace/export with concrete shape compilation still required; dynamic value-dependent output dimensions are a separate problem. JAX Refs support mutation under restrictions ([Ref semantics](https://docs.jax.dev/en/latest/array_refs.html)), [buffer donation](https://docs.jax.dev/en/latest/buffer_donation.html), effects via [callbacks](https://docs.jax.dev/en/latest/external-callbacks.html) and FFI with derivative/batching/sharding rules. Don't tell engineers JAX can't mutate, can't express recursion, can't compute Taylor or can't do higher-order differentiation. Prove Eshkol can preserve ordinary first-class source semantics across defined compiled transformations with fewer rewrites, exact arithmetic and controlled effects, while reaching same backend efficiency. Custom derivatives ([JVP/VJP](https://docs.jax.dev/en/latest/301/custom-jvp-vjp.html)) have mode-specific constraints; compare them honestly, including JAX Jet, not just nesting naive grad.

**Contract boundary.** OpenXLA [PJRT integration](https://openxla.org/xla/pjrt/pjrt_integration) and [StableHLO spec](https://openxla.org/stablehlo/spec) give compiler/runtime and artifact operations; [portable artifact compatibility](https://openxla.org/stablehlo/compatibility) is about serialized semantics within defined windows, not cross-device bit identity or arbitrary new ops/custom calls. Record portable target version, explicit sharding, compiler configs and executable backend, dynamic dims and shape constraints, custom-call ABI and derivative applicability. JAX export has its own [artifact contract](https://docs.jax.dev/en/latest/export/export.html); raw HLO text is not a versioned interchange guarantee. Separate serialization validation and exact artifact provenance. Own Eshkol HIR/MIR semantic frontend; lower only legal arithmetic regions, retain native runtime path for symbolic data, exact arithmetic, runtime irregular loops, effects and continuation semantics, with explicit typed boundary, device buffers and asynchronous lifetime contracts. Lowering should always either implement semantics or refuse. Do not silently call a different backend to produce a plausible result. Add a portable execution backend only once the shared representation is stable.

**Backend optimization.** XLA is shared across JAX and other frontends; [GPU architecture](https://openxla.org/xla/gpu_architecture) uses transformations, layout/fusion, libraries and code generation. Use the same pinned device compiler as a reference. Build IR diff and trace equivalence on pre/post lowering, canonicalize rank/stride/device/shape, activity/proof metadata, preserve alias and effects; fuse across primal and reverse where legal. Plan graph regions across function calls and structured loops. Cache bounded by target dtype/shape/bounds, all effects/layout/semantics flags, device and compiler identity. Measure recompilation and cache-churn tails. Dynamic shape schedule: exact static specialization cache, bounded symbolic/padding specialization when costs favorable, true dynamic lanes only where verified. Never let a host condition evaluated during trace silently freeze future values. Stress dynamic shapes prime/odd, empty, ragged, different batch lengths and data-dependent trip counts, mask-aware normalization. Check cache invalidation hot-dialect/session and ABI changes.

**Kernel program.** JAX [Pallas](https://docs.jax.dev/en/latest/pallas/index.html) supports platform-specific Mosaic GPU and TPU programming; current NVIDIA Hopper/Blackwell and TPU/SparseCore targets are distinct, not universal kernel portability. Standalone Triton [3.9.0](https://pypi.org/project/triton/) is an optimized DSL opponent. MLIR [bufferization](https://mlir.llvm.org/docs/Bufferization/), [Transform dialect](https://mlir.llvm.org/docs/Dialects/Transform/), [SparseTensor](https://mlir.llvm.org/docs/Dialects/SparseTensorOps/) already bring alias/effect analyses and programmable schedules (one-shot function-boundary recursion unsupported); [TVM Relax](https://tvm.apache.org/docs/deep_dive/relax/abstraction.html) offers symbolic shape/dataflow and low-level TIR; [IREE](https://iree.dev/guides/deployment-configurations/) offers edge/native deployment; these are benchmarks/options, not things to copy indiscriminately. Kernel triage: roofline O(bytes) vs O(FLOPs), layout conversion, host-device overhead, launch fusion and GPU occupancy. Rank measured speedups by affected end-to-end runtime; if only 10% of step is optimized infinitely, maximum speedup 1/0.9=1.111×. If eliminating 40% memory traffic from a bandwidth-bound kernel that occupies 60% of time, ideal application speedup 1/(0.4+0.6·0.6)=1.316× before other limits. Spend on large affected fractions. Use vendor BLAS/cuDNN/rocBLAS/MPS when optimal; only own kernel when demonstrated advantage or missing operator. Match compiler flags, thread/stream, layout, precision and hardware. Test matmul/GEMV, batched, reductions, softmax/RMSNorm, attention, scan/retention, conv, FFT, scatter, sparse and geometric ops, all odd shapes plus nonfinite inputs, masking and empty reductions. Compare strongest tuned Pallas/Inductor/Triton/BLAS lane on each supported backend.

**Distributed.** JAX [parallel/sharding](https://docs.jax.dev/en/latest/parallel.html), explicit [shard_map/manual collectives](https://docs.jax.dev/en/latest/201/shard-map.html), and [Shardy](https://openxla.org/shardy/dialect_agnostic_sharding) leverage compile-time mesh and graph constraints. Implement typed logical axes/placements and validate layout constraints, shape bounds, uneven shard policy, padding, collective orders and event/ownership. Use Shardy/GSPMD and vendor collectives for scale first; one native mesh protocol for deterministic/exact semantics and explicit failure contracts. Strong scaling and weak scaling both; distributed data/parameter/checkpoint identities independent of rank topology. Native socket/peer work is appropriate for heterogenous jobs, not a drop-in high-bandwidth synchronous training replacement. Test 2/4/8 accelerators with actual topology, then multi-host network; timed collective bytes, overlap, communication cost, rank straggler, abort and restore. Exact summation: define permitted exponents, overflow bounds, fixed-point scaling and nonfinite policy; exact accumulation does not automatically imply bit-identical floating results at every device (FMA/reassociation and transcendental kernels differ). Track deterministic semantics and device-specific fast mode separately.

**Hardware matrix.** JAX's [installation](https://docs.jax.dev/en/latest/installation.html) includes supported CPU/CUDA and plugin-specific AMD/Intel and TPU availability; Apple GPU is not guaranteed by the same distribution. Compare Metal Eshkol against PyTorch MPS, MLX, or a verified available JAX plugin, not JAX CPU while Eshkol uses GPU. Compare CPU only separately. Require actual real device qualification for each advertised platform, microarchitecture, dtype, dynamic shape and mode. Compute allocation/licensing remains a prerequisite and owner decision. No simulated CPU validation reported as TPU. Maintain hardware manifests for both company-owned and externally authorized accelerators; unavailable hardware stays explicitly unverified.

**Fair production bar.** [MaxText](https://github.com/AI-Hypercomputer/maxtext) contains JAX/Flax/Optax/Orbax/Grain training code and vendor-specific configs, not generic JAX performance alone. [MaxText model tiers](https://github.com/AI-Hypercomputer/maxtext/blob/main/docs/reference/models/tiering.md) report per-system throughput and utilization. [MLPerf Training v6.1](https://mlcommons.org/2026/11/mlperf-training-v6-1-results/) has a measured time-to-defined-quality discipline, including large posttraining workloads. Do not compare company small single-node tests to published multi-chip systems. Use mini then realistic controlled model and same data/quality/hardware; once available run the same official workload or say benchmark-inspired, not MLPerf-certified. Use [benchmark synchronization guidance](https://docs.jax.dev/en/latest/benchmarking.html), not just wallclock around asynchronous `jit` calls.

## 5. PyTorch and the production stack are different opponents

Official [PyTorch 2.16 GA](https://dev-discuss.pytorch.org/t/pytorch-2-16-0-general-availability/3689), Dec17, [release](https://pytorch.org/blog/pytorch-2-16-release-blog/). Current PyTorch is not merely eager Python autograd. Its compiler guards Python graph capture and can graph-break/recompile; [torch.export](https://docs.pytorch.org/docs/2.16/export.html) produces a constrained graph; [AOTInductor](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler_aot_inductor.html) produces a non-Python consumer artifact; [torch.func](https://docs.pytorch.org/docs/2.16/func.ux_limitations.html) compositions have side effect/mutation/vmap constraints, and custom functions have mode rules ([extension guide](https://docs.pytorch.org/docs/2.16/notes/extending.func.html)). Eshkol's native semantics can avoid some tracing constraints, but test against best legitimate structured variant and fully compiled mode, not graph-breaking bad code. CPU dynamic eager and optimized compile are separate controls; use real matched PyTorch/XLA plugin where investigating TPU, not assume PyTorch core on TPU matches JAX version.

**Production training.** PyTorch [FSDP2](https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html), [DTensor](https://docs.pytorch.org/docs/2.16/distributed.tensor.html), [tensor parallel](https://docs.pytorch.org/docs/2.16/distributed/tensor.parallel.html) and [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/stable/zero3.html) combine optimizer, parameter and gradient sharding, uneven placements, asynchronous collectives, and offload. DeepSpeed v0.20.4 tagged Dec22; development docs label a newer version, pin runtime exact [release](https://github.com/deepspeedai/DeepSpeed/releases/tag/v0.20.4). Eshkol needs native training contract (master weights/dtype, optimizer state, loss scale, steps, learning rate schedule, gradient accumulation/clipping/tied weights, data cursor and RNG), activation rematerialization/checkpoint policy, memory/communication planner and explicit fault behavior. Compare DDP, FSDP2 and ZeRO with appropriate tuning. Layout/sharding, mixed precision, per-step correctness, memory allocated vs reserved, actual CPU RAM, I/O and network, and time-to-target. Test tied embeddings, uneven head/shards, MoE expert top-k routing including skew and empty rank, conditional gradients and unused params. CPU/NVMe offload separate cost lanes; no false same-hardware gains by allowing one with larger memory. Support typical optimizer families SGD/momentum, Adam/AdamW, Adagrad/RMSProp, factored optimizers and parameter-group semantics insofar as actual benchmark model uses them; numerical state continuity after resumption is a mandatory gate.

**Checkpoints/data.** [Distributed Checkpoint](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) supports reshard, async and explicit compatibility scope, [serialization](https://docs.pytorch.org/docs/2.16/notes/serialization.html) includes storage sharing and weights-only loading policy, not blanket untrusted safety. Eshkol's model IO is existing substrate, so extend the format/contracts instead of writing successor incompatibly: stable tensor name/schema/shape/dtype/strides/endian/offset/alias and optimizer group/step, rank metadata, tokenizer/config/model identity, seed and sampler cursor. Atomic pair publication and checkpoint restore: stage→validate→commit; no stale partial artifact appears current; malformed/truncated/dup/missing shard/offset invalid/unsupported dtype refuse before allocating uncontrolled memory. Test bitwise same-topology next 20 steps, topology change within exact or declared tolerance under changed reduction, after crash at every stage. Hash exact user-provided checkpoint bytes separately from model transforms; avoid unsafe deserialization. [DataLoader](https://docs.pytorch.org/docs/2.16/utils/data.html) maps/iterates, workers need deterministic shard semantics ([reproducibility](https://docs.pytorch.org/docs/2.16/notes/randomness.html)). Eshkol's streaming pipeline must support parallel load, padding/bucket/preprocess, pinned/async copy, backpressure, distributed sampler and deterministic resume. Test 10,003 IDs, 1/2/4 workers/ranks, 3 epochs and restart at item 3,181; identities not just total count. Interface Arrow/DLPack/NumPy/PyTorch/JAX with ownership/stream/one-time deleter, alias/tied tensor metadata and no-copy refusal. Do not pretend these industry interfaces transmit gradient tape or universal shape support.

**Serving:** [vLLM 0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) Dec25; [SGLang 1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) Dec22. Both highly optimized serving systems, not competitors on general-purpose language semantics. They support scheduling, caching, prefix sharing, speculation, expert/tensor parallel and continuously improving runtime. Eshkol should start with explicit model adapters and a native service/agent layer, then own native inference points where the whole stack gains real cost/quality. Implement versioned model/tokenizer/cache identity, admission/batched scheduling fairness, cancellation/reclamation, streaming OpenAI-compatible protocol where applicable, model revision isolation, output/adapter/cache correctness, metric instrumentation, prefix and KV memory policies, kernel specialization, quantization/precision contracts. Never count separate compressed model or different scheduler as compiler speed improvement. [vLLM serving benchmark](https://docs.vllm.ai/en/stable/cli/bench/serve/) supports latency/goodput; choose same model/checkpoint and generation behavior, no speculative/prefix features under raw baseline, then optimized matched feature sets. Distinguish exact weight identity from approximate quality, and time/cost of all failed requests and idle resources. For each input/output bucket (256/128, 2k/256, 8k/512, 32k/512, larger only if supported), test concurrency 1,8,32,64,128 and open-loop arrival 0.5–16 req/s up to saturation; 0/50/95% shared prefix separately. p99 only with enough samples (e.g. ~1,000 successes per target and 3 restarts, otherwise uncertainty); report TTFT, TPOT, end-to-end, throughput, accepted goodput, failures, memory and tax of context/cache. Test stale model prefix, cross-adapter cache invalidation, cancellation reporting, timeout/queue, retries, malformed streaming output, overload and recovery. For user-stack integration, keep stateless inference lane distinct from persistent agent/interactive state; demonstrate exported receipts for both. No public pricing claims from this exercise.

## 6. The decisive case study: turn the 65-line demo into irrefutable proof

The supplied transcript does not contain both original source files, only the discussion. We cannot certify exact 65 vs 97 lines or identical semantics from it. Author attribution to XES as model source should be preserved; Eshkol reimplementation is the language demonstration. Use the user's exact code, reference PyTorch code with consent/licensing, and a third idiomatic JAX implementation (and optimized variants) in a frozen benchmark repository. Count source tokens/bytes after common conventions (comments separately), separately dependencies and adapters. Keep identical parameter tensors, initialization, shapes, data, seeds, state update order, position/normalization conventions, mask, epsilon, losses, AdamW update and training/inference modes. The term “paged” in this block means a fixed associative memory abstraction; do not conflate it with physical KV paging in vLLM. An 8-slot memory does not establish an accuracy or scalability guarantee. If architecture variants differ, publish that as a separate experiment.

The core mathematical reference (simplified retention, not the original authors' complete networks) is q_t and k_t in R^d, v_t in R^e, state S_t=γ S_{t−1}+k_t v_t^T, output y_t=q_t^T S_t. Expanding the recurrence gives y_t=Σ_{j≤t} γ^(t−j)(q_t^T k_j)v_j. The naive dense representation is O(N²) in sequence length; recurrence O(N d e) given fixed feature widths, O(d e) state, not necessarily constant training tape. Chunkwise execution can carry the same state and parallelize within a chunk if the algebra and normalization are consistent; fixed-size associative memory scores softmax(q K^T) V, cost proportional to slot count, not automatically the same as external state writes. Spherical update normalization needs a declared zero-vector rule. RetNet's [primary paper](https://arxiv.org/abs/2307.08621) provides parallel/recurrent/chunkwise prior art; nGPT's [normalized Transformer](https://arxiv.org/abs/2410.01131) is prior work on unit-norm representation, not evidence this specific hybrid is identical. The target comparison should include same actual normalization and trainability, not merely sketches.

New executed **synthetic reference** in this package (Python/NumPy, no Eshkol model or PyTorch runtime): 36 dense/recurrent comparisons at seeds 17,23,42, N=1/7/31/128 and γ=.125/.75/.99, maximum 4.2633e−14 absolute discrepancy; 180 chunk-state invariance checks, 27 causal tests, nine analytic reverse-gradient directional contractions checked against centered finite difference (max absolute difference 9.75e−9); 36 fixed-slot softmax normalization and unit-norm checks each; three deliberate wrong-exponent/reset/decay mutants rejected. Exact scalar Fraction oracle q=(2,−1,3), k=(1/2,−2,4/3), v=(3,1/5,−1), γ=2/3 gives outputs and γ derivatives [(3,0),(−3/5,−3/2),(−14/5,24/5)]. This is a reference fixture, not validation of the posted implementation. Finite-difference is a coarse low-order corroboration only; exact rational/analytic references take precedence. A direct comparison is still necessary.

**Conversion to production-quality demonstrator:** Phase A source-pair numerical/gradient parity (parameter and state boundaries, full logits/loss/gradient arrays, one and ten optimizer steps), tamper controls for mask, state reset and normalization. Phase B characterize O(N) recurrence vs O(N²) dense and chunkwise throughput at widths 64/160, layers 2/6, seq 128/512/2k/8k/32k, GPU kernel/fusion/peak VRAM; compatible gradients/no illegal in-place update. Phase C use same byte corpus splits and held-out bits/byte, equal token budget, at least three independent seeds, quality vs wall/time and memory; then scale approximate parameter sizes 12M, 100M, ~0.5B with hardware admission, shared tokenizer when appropriate, identical optimizer and dataset; no claims about frontier capability from toy data. Phase D actual checkpoint resume, device sharding, generated artifact, external clean install and replication. Phase E extension: add symbolic constraints, exact metric/geometry and a structured logic or differentiable resource-control component genuinely native to Eshkol. Measure extra code and runtime in both systems. This demonstrates the user's original point *and* makes the prototype relevant for real AI training. It is a research architecture fixture, not a new claim of model SOTA.

## 7. Scientific computing and the rest of the ecosystem cannot be an afterthought

Grok's response stops at ML infrastructure. Eshkol must target numerical analysis and programming language ecosystems too. **Julia/SciML/Reactant** is a stronger holistic foil than plain Python. [Reactant](https://enzymead.github.io/Reactant.jl/stable/index) already compiles Julia through MLIR/XLA and supports Enzyme-based AD; its [probabilistic programming](https://enzymead.github.io/Reactant.jl/stable/tutorials/probprog/) and [kernel tutorial](https://enzymead.github.io/Reactant.jl/stable/tutorials/kernels) show real overlapping ambitions. Its [FAQ](https://enzymead.github.io/Reactant.jl/stable/introduction/FAQs) distinguishes frozen vs tracked scalars and async timing. [Enzyme](https://enzyme.mit.edu/) differentiates analyzable LLVM and MLIR; [current Futhark AD](https://futhark-lang.org/docs/prelude/doc/prelude/ad.html) supports nested differentiation in its array-language domain. They are serious alternatives, not proof Eshkol is unoriginal or inferior. Specific competitive advantage must come from cross-domain contracts and optimized composition, not merely no Python or using LLVM.

**Scientific methods**: the [SciML benchmark suite](https://docs.sciml.ai/SciMLBenchmarksOutput/stable/) and [ODE AD comparisons](https://docs.sciml.ai/SciMLBenchmarksOutput/stable/AutomaticDifferentiation/SimpleODEAD/) are work–precision studies. Eshkol's existing LU/QR/SVD/Cholesky, FFT, numerical AD and documented basic solvers are strong starting points. Need stable dense/sparse linear algebra, status/conditioning, adaptive and stiff ODE/DAE, nonlinear optimization and least squares/constrained solve, event detection and controller semantics, sparse Jacobian/Hessian, integrators and differentiation through adaptive solvers, continuous vs discrete sensitivities and implicit derivative proof. Add PDE discretization and iterative sparse linear solvers after correct building blocks; geometry manifold operations and tensor-network differentiation with gauge/degeneracy/truncation semantics. Test Robertson stiff chemistry (mass and positivity, stiffness accuracy), Lotka–Volterra or parameterized exponential sensitivity, event-time derivative, ill-conditioned Hilbert system, generalized eigenvalue with phase/degenerate subspaces, Poisson sparse solve, inverse problem with gradient/parameter recovery under noise (independent seed and known truth). Compare work–precision curves, not unconditional fastest, and distinguish field exact algebra vs numerical stable methods. Signed zero, NaNs, Inf, interval enclosure and arbitrary precision must have explicit numeric semantics. Exact AD through an approximate integrator means exact derivative of its implemented map, not automatically derivative of the continuous equation.

**Interoperability:** do not reimplement NumPy/SciPy/Pandas/R API for feature count (W5 already rejects that). Integrate the workflows. [NumPy DLPack](https://numpy.org/doc/stable/reference/generated/numpy.from_dlpack.html) explicit copy=False refusal and [Arrow C Data Interface](https://arrow.apache.org/docs/format/CDataInterface.html) support interoperable in-process arrays and columnar data; Arrow IPC for cross-process. Versioned tensor ABI must specify byte order, layout, dtype, alignment, strides incl negative and zero, contiguous/noncontiguous, read-only, ownership, external lifetime, device stream, one-time deleter and error semantics. Prove no-copy with pointer/storage and lifetime checks, not only peak RSS. Cross-device incompatible must copy explicitly or refuse. AD transforms need explicit derivative rules across boundaries, not promised by DLPack. [TensorFlow SavedModel](https://www.tensorflow.org/guide/saved_model) has named serving signatures and portable graph/assets; [ONNX](https://docs.pytorch.org/docs/2.16/onnx.html) export has opset/shape scope. A native `.eshkol-model` checkpoint does not imply cross-runtime callable graph export. Stage export earlier if it supports a buyer, but change W5 sequencing by owner decision only; interface contracts and SDK qualification can happen now. Match output, unsupported ops preflight and clean consumer use. [Safetensors](https://huggingface.co/docs/safetensors/index) safe tensor interchange with explicit metadata, tied alias and optimizer identity need additional contracts. Support importers and adapters for weights/config/tokenizer before training/serving; maintain official license matrix on each model.

**Edge and native:** [Apple MLX](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html) unified-memory and distributed capabilities make it a fair Apple-specific comparator. Track async lazy materialization, Metal device receipts and memory. [Burn ONNX import](https://burn.dev/books/burn/onnx-import.html) and [Candle](https://github.com/huggingface/candle) demonstrate native Rust execution and browser model demos. [Modular Mojo/MAX](https://docs.modular.com/) demonstrates performant native kernels/serving but language and runtime capabilities distinct. [RAPIDS cudf](https://docs.rapids.ai/api/cudf/legacy/developer_guide/cudf_pandas/) includes fallback and controls. Eshkol should guarantee explicit device/host routing and best possible cold deployment footprint (MIR/zero-LLVM SDK, native C11, WASM offline) then prove application latency, memory and battery/energy where measurable. Compare with IREE, MLX, native C, Rust, WebGPU and specialized libraries on the same platform. Build a package/multiarch matrix and reproduce exact release artifacts, with ephemeral clean test containers/VMs and capability checks. No fake uniform capability across every OS/drivers. R's [renv](https://docs.posit.co/ide/user/ide/guide/environments/r/renv.html) illustrates lockfile and restore. Preserve Eshkol package lock, no conflicting ABI/FFI or toolchain; include complete SDK, lockfile checksum, dependency resolver, reproducibility, supply-chain receipts, offline install scope, documentation snapshot and actual examples.

**Data and serving orchestration:** [Ray Serve](https://docs.ray.io/en/latest/serve/production-guide/fault-tolerance.html) and [Ray training checkpoints](https://docs.ray.io/en/latest/train/user-guides/checkpoints.html), Slurm and orchestration are complements. Prefer adapters and deploy standard tools via Eshkol ABI until actual native improvements justify replacement. Service health/readiness/backpressure/cancellation/idempotency, TLS credentials via ingress, resource limits, audit metadata, graph version, queue policy, timeout/circuit breakers and metrics. Socket collectives are not equivalent to cluster orchestration, TLS is not complete security, and a single hardware success is not an SLA. A PUC/peer mesh design can securely coordinate deterministic independent simulation or inference jobs with explicit capability, data privacy and receipt semantics; tightly synchronous training is a different network/latency regime. No performance projection from peer count.

**Quantum and formal systems:** [OpenQASM3](https://openqasm.com/versions/3.0/intro.html) specifies circuit/control/timing language, not particular hardware runtime; [Qiskit Aer](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html) demonstrates multiple simulation methods and selected GPU support. Moonlab and QGTL from user's stack make an exciting concrete integration target, plus SbNN and libirrep for spin/representation geometry. Need a compatible device/session adapter with exact simulator golden data (Bell/GHZ/endian/reset/measurement/conditional), circuit gradient and small VQE/QAOA (same ansatz, shots, Hamiltonian, optimizer, precision; shot noise confidence vs exact statevector), geometric tensor and symmetry tests. Distinguish physical QPU vs simulator, exact parameter shift conditions and adjoint availability, tensor network cap/truncation, QEC syndrome/provenance and resource budget. Integrate type/linear/qubit proof obligations, external checker and source/IR proof architecture. Prove the declared supported compiler fragment; keep type safety, finite proof checks and physical quantum operation verification separate. No claim of quantum advantage from a classical simulator or certifying the full hardware design. The v2.0 roadmap owns unified differentiation, quantum typing and formal verification; existing quantum functionality need not wait for it, but it must be evaluated on its admitted scope.

## 8. How to win by doing things in Eshkol that are hard in framework stacks

These are six high-value flagship applications, selected because they exercise multiple layers of existing technology, not toy list benchmarks. Each should have a small exact witness, an actual application-mode program, an independent alternative and publication-quality receipts. The point is to make Eshkol's additional semantics useful enough that even good Python users want it. The mathematical fixture corpus in Appendix A is the detailed adversarial foundation.

**F1. Differentiable scientific inverse problem with mathematical certificates.** Simulate a constrained dynamical system, solve for parameters, differentiate implicitly, certify residual/range bounds and produce an inspectable result. Include exact small algebraic fixture, stiff adaptive solver and event-time case. Eshkol's calculus, symbolic, exact values, interval/Taylor models and native deployment should operate together. Compare Julia SciML+Symbolics+interval/sensitivity tooling and JAX/PyTorch solver+autodiff, with same integrator target error and derivatives. Time-to-correct fitted parameters and certified enclosure, coefficient/time/memory curves; report if alternative achieves same with less glue. Domain checks for singular Jacobian, denominator pole and nonconvergence; no “all inputs” derivative guarantee.

**F2. Differentiable program construction and logic.** A small weighted logical inference/search system with discrete exact proof witnesses, continuous scoring learned by AD, event identity and uncertainty semantics. Test bounded symbolic result vs independent enumeration, compare candidate scoring distinct from proof correctness. A differentiable estimator is not an exact derivative of a discrete decision; calibration, score-function/relaxation and bias must be labeled. Teach symbolic stage in PAIP in Eshkol and learned/geometry stage in SINSCP, using SICP/Little Eshkoler as foundations. Compare Prolog/SMT+JAX/PyTorch/SciML bridge and Lean formal layer; exact solved constraints and reuse of native closures, less integration code, independent proof output. Avoid proprietary Noesis logic details; demonstrate independently reproducible public educational fixture and later native application. This is much more compelling than just training an MLP in a shorter DSL.

**F3. Geometric hybrid quantum/classical optimization.** Small qubit QGT analytic derivative fixture with gauge invariance and rank singularities → VQE/natural gradient, exact/reference expectation and proof of norm/bounds, optimize over mixed manifolds, deployment with verified circuit/measurement receipt. Use QGTL/Moonlab and public supported APIs; compare JAX/PennyLane or Qiskit/PyTorch complex AD, Julia geometric libraries. Fix shots/method/conditioning/damping, error and runtime. Agent should be able to request task, run it, and hand over independent result/receipt. Later PUC independent execution with signed replay is a distinct workflow. Run simulator first, real external QPU only with explicit authorization.

**F4. Recurrent/geometric architecture from the post.** Establish numerical/gradient parity across the original pair and JAX, then same loss/time/memory at size tiers, resilience, AOT serving and controlled resource use (Section 6). Add Eshkol-only functional composition of recursive differentiable state and certified geometry as extension. Train/serve from a single mathematical definition where legitimate. Split storage/precision/model changes into separate treatment. This is the fastest narrative to show expressiveness x accelerator coverage without claiming a frontier model already exists.

**F5. Native resident agent and incremental reasoning.** DBSP query updates, typed state, symbolic/soft goal search, explicit stable transaction/receipt and bounded memory/latency, network concurrency. Test one fact changes, not full reexecution; measured work proportional to relevant changes where algorithm allows vs current batch computation, not O(1) for arbitrary update; no stale answer, no cross-world state leak. Verify replay at quiescent checkpoint, exact update semantics, no hidden GC/allocations in declared domain and explicit managed domain policy. Feed safe educational data; no claim that existing private Noesis/Selene capabilities or peer network are commercially certified. Native language/runtime should compose computation and agent-facing deployment, with an independent reference. This aligns W1 and ADR-0067 conditions/interactive frames and v1.5/1.5.1+.

**F6. One portable scientific artifact:** notebook/CLI/browser embedded SDK for F1 or F3. Reproduce same outputs on native VM, LLVM AOT and WASM and C11 where available; no transitive Python runtime; optional precise hardware if available; export outputs/receipt, use from C/Python/Rust/Fortran without rewriting. Bench cold install size/latency, offline capability vs a supported counterpart, and user trial. Teach with Fieldbook, The Little Eshkoler, SICP/PAIP, direct browser/native downloads. Use public numbered tests and independent runner. An agent ships a real working utility from docs and a third person reproduces it. This is an adoption win, not just kernel speed. Track success per install/platform, first-use completion/time and developer extension, support requests, issue resolution and retention.

## 9. Release integration, milestones and staffing assumptions

**A. v1.4.1 (ABI/connection candidate)** qualify what is already built, not redesign. Freeze source + artifact + dependency/ABI/layout/persisted format versions, resolve counts and live docs; cold unpacked CMake/pkg-config and Python/DLPack consumers, rollback/old-artifact migration matrix, target platform tests including WASM and exact arithmetic; current CTest required failures/skip/no-match must fail the release gate. Keep proof replay separate. Candidate release should be reproducible with public evidence by platform. Merge only focused validated changes. Stable source snapshot must have explicit supersession of archived “prepared/shipped” dates.

**B. v1.4.2 correctness and v1.4.3 exact numerics** use existing parser/control, macro/import, shape, linear and higher-order AD work; correct bug stop-the-line. Load AD/tensor op matrix and Appendix A exact/analytic oracle, branch and dynamic effect tests, shape/dtype/device refusal, no quiet conversion. Separately interval/Taylor bounds and proof replay, directed rounding, bignum/rational lifetime and numeric precision. Reach comparative language wins on CPU and snapshot reproducible source/metrics before hardware. Draft portable checkpoint and data contract now; implement against frozen ABI not a later unproven IR.

**C. v1.4.4 portable/recovery** cross-engine same exact corpus, tagged package installers, cold consumer, durable model/optimizer checkpoint, restart and sharded metadata tests, reproducible builds/packaging/upgrade, baseline memory ownership. ABI-dependent promises not yet AOT on every platform; produce availability table. ADR-0067 phases 0–3 run in parallel behind nondefault experiments and parity gates, verified MIR/ESKB and LLVM-free hosted build first. C11 backend and baseline JIT are phase 4/6; never destabilize shipped runtime for a speed demonstration. Merge when parity passes, and report empirical differences.

**D. v1.4.5 accelerator** stable feature gates rather than old numbering: XLA-BUILD, PJRT-CPU, PJRT-PHYSICAL, OP-SURFACE, GRAD, GEOMETRY, REGION, SHAPE-CACHE, TRAIN-STEP, BF16, SHARD, CHECKPOINT, END-TO-END. Current script S0/S1, branch historical S0–S9, roadmap S0–S8; map them, add newer signed execution evidence rather than reset all work. Require per device platform GPU/TPU and same quality where claimed; no device gate based on host parity. F4 on physical device before claiming production train/infer; actual geometric LLM recipe named by canonical roadmap separate from toy. Complete optimizer state/resume/atomic reassembly before release. If target TPU unavailable, hardware gate is blocked, not passed; other lanes can be released in supported scope if owner redefines release, but current mandatory `.5` contract not silently weakened. Do not publish v1.5 before it.

**E. v1.5.0 intelligence + 1.5.1 resident** core.dbsp library GA, native product PGO, symbolic/learning integration (some items implemented upstream already), mesh separately measured, proof-aware symbolic/gradient consumer. Explicit v1.5 oracle replacing historical placeholder; ensure native mesh bit identity vs fast mode. v1.5.1 circuits + bounded resident sessions and doc truth. This is where F2/F5 become durable prototypes. Native mesh assurance not a substitute for PJRT sharding. W1 carries the long program to v2.0; v1.6 staged AD ABI, sparse/reasoning and multi-host, v1.6.1 scratch plan + region proof, v1.7 recursive IVM/staged optimizer/capsules and synthesis, v1.8 memory Z-set and recurrent AD, embedded platforms; v1.8.1 WPO and fault tolerance, v1.9 incrementalization/dependent/quantitative types, v1.9.1 recovery/debugging, v1.9.2 spill and reflective synthesis, v2.0 unified differentiation, training-performance and quantum/formal verification. Built-ahead capabilities stay recorded; milestone semantics must still pass. Do not interpret these historic calendar dates as promises.

**Parallel campaign proposal, not estimated staffing guarantee.** Assume at least four to six active, competent implementation lanes and access to a CPU matrix, actual Metal/CUDA and intended TPU plus multi-GPU later. The same person cannot be simultaneously QA independent and implementation owner; reserve independent verification lane. If one founder/agent is sole bottleneck, narrow scope by explicit schedule rather than lowering gates. For each lane use dependencies in task ledger, release calendar controlled by gate receipts not story points. Suggested 16-week envelope:

- Weeks 1–2: freeze source and release identities, stabilize existing candidate/ABI gates, fix benchmark truth and receipt schema, design target matrix, run synthetic and small CPU reference pair. Prioritize source-comparison proof fast. Start fail-closed XLA gate repair and existing branch admission in parallel. Exit: reproducible CPU benchmark, exact small retention parity and explicit missing cells, current tag/candidate discrepancy resolved, no unsupported claims propagated.
- Weeks 3–4: complete `.2/.3` compiler/AD/shape/exact regression suite and native interop contracts, implement data/checkpoint format, prototype true same-plugin numeric kernels. MIR Phase 0 (production ESKB, no silent fallbacks) in experimental branch, not blocking released code. Core correctness acceptance and reviewer replays. Exit: 3 engine scoped exact semantics, identity-linked receipts, first outside learner can reproduce F1/F4 small CPU.
- Weeks 5–8: `.4` portable package recovery, actual PJRT CPU + physical single-accelerator route and typed operation surface, region/shape cache/grad/geometry/bf16, one real train step and complete checkpoint; compile cache and allocator metrics, cross-engine reference. In parallel build streaming data and interop examples, scientific solver/exact proof ledger and first native portable artifact. Exit: actual accelerator receipts, not CPU substitution. Compare JAX/optimized PyTorch on small model with quality and synchronized performance. Fix losses.
- Weeks 9–12: actual multi-device sharding, dynamic shape profiles, vendor collectives and measured normalized scaling, end-to-end train+infer and atomic recovery; `.5` gate if all physical targets available. Bring optimized serving adapter, evaluate F4 through real model and benchmark against specialized serving with identical settings. Continue MIR phases/benchmark, F1/F3 independent scientific demo, package it with full contracts.
- Weeks 13–16: if `.5` published then qualify 1.5.0 independent native mesh/data-parallel, DBSP/Noesis-facing public fixture and early bounded resident session; external reproduction of three flagship workflows. Tighten matched baselines to strongest compiler/kernel improvements rather than only prevailing weak variants. Decide what to extend based on measured results. If release prerequisites slip, publish reviewed progress in aggregate and move 1.5.0; do not move goals behind fake positive claims.

Hardware cost assumptions: no rental or compute authorization in this task. Estimated time/cost depends actual target GPUs/TPU, device-hours, access windows, energy prices and staff. For a run with N accelerators at metered cost C per device-hour and elapsed H hours, cost=N·C·H plus CPU, storage, I/O and idle/rollout overhead; compare at specified quality. A 2B model with BF16 weights alone ~4GB decimal; optimizer moments FP32×2 add ~16GB, FP32 master weights ~8GB if used, BF16 grads ~4GB, activations and temp/workspace extra. Real capacity model uses actual tensor sizes/optimizer precisions, activation checkpoint policy, sharding/residency, batch/context and backend allocator. Even if no accelerator funds, CPU, interpreter, exact math, gate semantics, small training and public educational deployments still make progress. Record each blocked hardware qualification, do not fabricate a result. No global 2–4 month guarantee but concrete sprint exit conditions make it an engineerable path.

## 10. Evidence and measurement contract (all future tracks obey this)

Create a single release truth graph with manifest version and predicate status per release+source+build+engine+device+dtypes+operator+mode+fixture. State vocab: `verified_native`, `verified_delegate`, `documented_unverified`, `implemented_source_only`, `planned`, `not_supported`, `not_tested`, `blocked`, `failed_gate`; tested device and host mixtures separate. Each row requires expected case count, executed identities, skips/waivers, artifact and input digests, source/CI job, comparison version, raw logs, platform, release context, reviewer and independent oracle. Only actual required non-SKIP executions can close a device gate. Every public claim links machine-readable receipt and exact scope. Browser docs generated from same manifest; do not update historic snapshots as current facts. Use current ICC capabilities and bind evidence to source, not a stale registry or code presence. ICC local evidence is scoped to the inspected source and cannot represent newer source automatically. Refresh/admit selected work by normal team procedures, not by altering its index in this review.

**Benchmark lanes:** semantic reference (exact where possible), identical algorithm/portable backend attribution, idiomatic same-task optimized framework, application-scale matched quality, optional full-stack enhancements as separate treatment, portability/productivity and robustness. Use common raw input/weights with SHA, same math precision (JAX x64 enable when required), BLAS/backend version, hardware/driver/clock/power caps, CPU affinity/threads, memory, topology, random seeds/datasets and optimizer. Pin versions; comparator map can adapt when next release legitimately available but preserve frozen baseline and rerun both. Choose tuned baselines with documented options; enable compile and vectorization for both, also eager separate. Do not compare NumPy CPU to Eshkol GPU as framework speed. No warm-up/caching disparities. Cold process start, compile during first call, trace/lower, device load, transfers/synchronization, first result, subsequent cache reuse and warm throughput logged separately. Randomized or paired alternating order, thermal policy, at least 5 processes and 30 warm timed iterations where feasible, store raw samples and bootstrap paired CI; increase sample count for tail metrics or clearly delimit. Pre-register thresholds and both per-cell and aggregate. Report absolute and relative time, not just speed ratio. Aggregate geometric mean only on common scope, all unsupported/failed cells visible and excluded from claimed performance with explicit denominator. Compare quality at equal error or time to predefined quality, avoid cherry-picked tasks. For claims across multiple metrics use all preregistered outcomes/adjusted inference intervals or descriptive complete matrix rather than selecting best individual p-values. Exact correctness and proof required before performance metric admitted. MLCommons [training rules](https://github.com/mlcommons/training_policies/blob/master/training_rules.adoc) and [inference rules](https://github.com/mlcommons/inference_policies/blob/master/inference_rules.adoc) are reference methodology; internal benchmark not official MLPerf. GradBench [adapter protocol](https://github.com/gradbench/gradbench) is useful cross-AD supplement. No contribution or external posting made.

**Proposed metric vector per case:** semantic oracle result + tolerance/conditioning; direct vs rewrite/delegate support; wall p50/p95/p99 and raw unit; compiler cold/trace/IR size; runtime cost, allocated/reserved/peak host+device memory; kernel launch counts/device bytes; energy where externally measured; quality and training/serving SLO; reproducibility, failure and recovery; portability and source complexity; outsider task success. Define faster=ratio using same unit, on the same matched test case, with CI and no validity loss. Define “strict dominance” for one preregistered metric vector: no metric worse beyond agreed equivalence bounds, at least one improvement beyond bound. All metrics may be won on selected cases; do not extrapolate to unobserved classes. Where Pareto tradeoffs occur, keep configurable runtime lanes; promise no hidden tradeoffs.

**Scientific precision contract:** exact rational/integer algebra tests expected exact equality; AD coefficient vs derivative factorial scale explicitly recorded. F64 well-conditioned numeric targets e.g. atol1e−10/rtol1e−8 and F32 1e−5/1e−4 are starting points only; use per-function conditioning, norm, precision, mixed dtype accumulators, and high precision/interval reference. Strict IEEE vs fast-math policy; nondifferentiability, singularities, branching, complex gradient conventions, custom derivative rules, stochastic estimator, ragged shape and dynamic controls are recorded independently. Certified interval result validated independently, not just sampled. Check device hardware mixed precision using bounded numerical errors, layer/optimizer step and actual quality retention, not one tiny tensor RMS metric. Bfloat16/FP16 exponent range and overflow handling differ; FP8 formats, scales and rounding require per backend. Device-target exact rational/bignum no claim if unsupported, explicit host region where correct. No performance comparison of exactness vs approximate different problem.

No engineering modifications are being made in this report. Agent execution should occur in reviewed isolated branches, not the user's live working tree; run minimal targeted regression before expensive jobs, then source-bound full release gate. Assign a different independent reviewer to verify outcomes. Every task is a proposal including owner approval/dependency for real device compute, publication and API/account changes where required.

One extra concrete cache falsifier for ESK-020: use the same multiset of 12 shapes as AAAABBBBCCCC and ABCABCABCABC, then randomized orders and cold/warm process/persistent restarts. In the included toy capacity-two LRU (compile cost4, specialized execution1, reusable generic compile5 and execution2), grouped compiles3 and costs24, cyclic compiles12 and costs60, generic costs29. Same histogram, opposite winner. This is an executed synthetic example, not how JAX/PyTorch/Eshkol's real caches necessarily behave. Collect actual guard/compile/fallback/cache bytes and device outcome, check cache thresholds and export semantics, and compare exact same shape/dtype/gradient cases. Optimizing only a grouped microbenchmark can give a misleading winner.

## 11. Operationalizing the work

The task ledger has 81 stable IDs, priority (P0 inherited by prerequisites of required P0 gates), release alignment, responsible lane, predecessor dependencies, exact acceptance and negative control, and source keys. It marks all tasks as proposed (not necessarily missing, because existing implementation may already satisfy them). The user should give the ZIP and handoff JSON to Astra/other agents; assign one task and first inspect exact current sources and existing receipts, select minimal patch or no-change verification, run target fixture in approved isolated worktree, document failures rather than reduce gate, then qualify at full milestone. Publication fences ESK-076–081 separately require prior publication and actual integrated feature receipts; ESK-050 defines the v1.5 oracle, not its final sign-off. Cross-task release dependencies are represented below; parallel work is allowed before predecessors finish but no admission before they close. The task-level DAG is validated for cycles; it is not a resource-loaded schedule or an automatic authorization to execute. Each external action remains subject to owner approval. Stable release/roadmap IDs and task IDs are not the same thing; do not alter canonical release naming outside team decision.

**First 72 hours I would assign:** ESK-001 through 006 and ESK-013 independently; ESK-063 obtains exact model source variants and freezes numerical oracle while ESK-037 starts production MIR correctness. ESK-007–012 semantic gate work on separate branches, ESK-026/027 checkpoint/interop contract and current branch admission, ESK-014 plan actual device availability. ESK-022 converts specific published immutable DAXPY weakness into a matched optimization task. Then choose observed Pareto losses (not conjecture) for ESK-023/024. The sustained effort is broader than Grok's list, and explicitly builds on the latest published plus locally examined plans rather than adding a blind rewrite.

**Reading route for developers:** executive verdict, Sections 1 and 3 (release and benchmark P0), Sections 4–5 (device/training), Section 9 (integration), Appendix B (task dependencies); mathematicians and SINSCP authors start Sections 6–8 and Appendix A. The whole dossier is also intended to identify unfinished scope: individual competently verified implementations can supersede tasks; no duplicate work simply because a legacy roadmap line is unchecked.


# Appendix A. Language expressiveness, differentiable semantics and mathematical correctness
**2026-12-28; public-source review and proposed acceptance suite.** No independent executions of Eshkol or comparator runtimes in this workstream. Dates are assessment date; rolling documentation must be pinned by the implementation team. Example expected values below are mathematical oracles, not measurement results. Do not infer support on a device/backend from a language guide.

## 1. The goal worth winning

The ambitious target is **one general-purpose, compositional language for exact symbolic reasoning, differentiable numerical programs, geometry and verified scientific computation, where the same user program can pass from specification to accelerator execution without silently changing mathematical meaning**. This is more demanding than beating one tensor library: it requires semantics, compiler, numerical methods, libraries and verification together.

Do not argue Turing-completeness, that Python cannot express Eshkol's mathematics, or that only Eshkol has first-class AD. Compare three separable capabilities:
1. Mathematical expressibility: whether equivalent computation can be written, including libraries and custom implementations.
2. Native composability: whether direct application, returned function, closure capture, recursion, higher-order transforms, exact arithmetic and declared effects compose on the supported backend without hand-writing derivative logic or changing the problem.
3. Engineering superiority: independent numerical correctness, code complexity (measured), compilation/runtime/memory, tooling, deployment portability. Strong evidence requires all three measured separately.

## 2. Public capability map and competitive prior art


**JAX.** Differentiable Python+NumPy, composable grad/jvp/vjp/vmap/jit, closures and recursion in permissive contexts; accelerator compilation. Experimental Jet implements finite Taylor polynomial propagation with derivative or coefficient convention. **Eshkol test:** Dynamic heterogeneous exact arithmetic, ordinary recursion/control flow across JIT/AD, first-class returned differentiable closures, nested modes, source-level symbolic+interval proof workflows. JAX fixed-shape tracing is an explicit contract, not absence of mathematical power.


**PyTorch.** Eager dynamic graph and torch.func composition, deep operator/distributed ML ecosystem. **Eshkol test:** Pure transform caveats for global mutation, data-dependent vmap branches, ragged output and randomness; compare eager+functionalized variants and modern compiler separately, not restricted vmap vs unconstrained Eshkol scalar loops.


**Julia + SciML + Symbolics + ForwardDiff/Enzyme.** Generic multiple dispatch, native functions, rational/BigInt numbers, symbolic model transformations, ODE/DAE/sensitivity methods, custom adjoints/implicit differentiation, distinct AD libraries. **Eshkol test:** Strongest holistic comparison: direct syntax and exactness under AD through native composite data structures versus generic Julia functions; demonstrate equivalent SciML sensitivity methods and equal accuracy. Package composition counts as a valid competitor, not a penalty by fiat.


**Enzyme.** Differentiation of statically analyzable LLVM/MLIR; optimization before AD, GPU/parallel/compiler research. **Eshkol test:** Eshkol language-level semantics and user-level composability; optimized kernels should compare Enzyme AD on same math, not handwritten unoptimized gradient. Avoid claim LLVM-level AD is unique.


**Futhark.** Functional parallel-array language, nested parallelism, JVP/VJP and arbitrary nested mode mixtures documented. **Eshkol test:** General recursion, closures, heterogeneous state and exact scalar arithmetic versus Futhark domain restriction; GPU array workloads may be stronger there. Give Futhark equivalent nonrecursive algorithms where possible.


**Dex.** Typed functional array research language, expressive index types and algebraic effects. **Eshkol test:** Shape/effect discipline and generated parallel code; validate whether Eshkol rejects wrong physical axis even when extents match. Dex experimental status is from its own README, not evidence of inferiority.


**DiffTaichi.** Source transformations over imperative simulator steps, preserving parallelism and arithmetic intensity. **Eshkol test:** Differentiable scientific programs with mutation: compare exact event semantics, gradients, memory and kernel scheduling. 2019 paper speedups are historical workload-specific comparisons, not current universal rankings.


**Swift AD.** Compiler-level differentiation features, differentiable function types/protocol-oriented use; public Swift 6.4/6.5 update indicates active work including throwing functions. **Eshkol test:** Higher-order callable contract, effect typing, differentiability diagnostics and deployment; label features available vs compiler main.


**Lean/NumLeanAD.** Formal functional semantics, proof-backed transformation lineage; former SciLean repo explicitly superseded by NumLean/NumLeanAD/new SciLean. **Eshkol test:** Integration of real proof obligations with executable lowering/roundoff receipts; theorem proving is not interchangeable with floating AD test pass.


**Research PL.** Siskind–Pearlmutter built-in AD in dynamic higher-order language (2016), CHAD compositional correctness and efficient implementation, Manzyuk et al. higher-order tag confusion. **Eshkol test:** Eshkol must outperform meaningful prior art and publish restricted-core semantic preservation, not imply priority for internal AD or first-class differentiation.


Public Eshkol README and guides document symbolic, forward and reverse AD, exact numeric tower, arbitrary-order Taylor, mixed partials, Taylor models, tensor operations and callable differentiation. AI_FOCUS identifies v1.4.0-connection nesting and exact tensor features. The numerical-tower guide still describes default f64 tensor conversion; test explicit exact dtype independently, not universal tensor exactness. Release notes describe backend parity historically, including earlier native-only nesting. Freeze exact tagged release, commit, compiler artifact and backend/feature matrix, rather than combining claims across master and older notes. These are publisher statements, not reproduced proof.

### Primary public source register (all accessed through search results during this assessment; not all full-text inspected)

- Eshkol: https://github.com/tsotchke/eshkol ; https://github.com/tsotchke/eshkol/blob/master/docs/guide/AUTOMATIC_DIFFERENTIATION.md ; https://github.com/tsotchke/eshkol/blob/master/docs/vision/AI_FOCUS.md ; https://github.com/tsotchke/eshkol/blob/master/docs/reference/language/numeric-tower.md ; https://github.com/tsotchke/eshkol/blob/master/RELEASE_NOTES.md
- JAX: https://docs.jax.dev/en/latest/higher-order.html ; https://docs.jax.dev/en/latest/jax.experimental.jet.html ; https://docs.jax.dev/en/latest/control-flow.html ; https://docs.jax.dev/en/latest/_autosummary/jax.lax.while_loop.html ; https://docs.jax.dev/en/latest/_autosummary/jax.closure_convert.html ; https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html ; https://docs.jax.dev/en/latest/_autosummary/jax.checkpoint.html ; https://docs.jax.dev/en/latest/hijax_custom_derivatives.html
- PyTorch: https://docs.pytorch.org/docs/main/func.ux_limitations.html ; https://docs.pytorch.org/docs/stable/func ; https://docs.pytorch.org/docs/stable/generated/torch.func.grad.html
- Julia/SciML: https://juliadiff.org/ForwardDiff.jl/ ; https://juliadiff.org/ForwardDiff.jl/stable/user/limitations/ ; https://docs.sciml.ai/SciMLSensitivity/stable/ ; https://docs.sciml.ai/SciMLSensitivity/stable/manual/nonlinear_solve_sensitivities/ ; https://docs.sciml.ai/Symbolics/stable/ ; https://docs.sciml.ai/Symbolics/stable/manual/taylor/
- Enzyme: https://enzyme.mit.edu/ ; https://github.com/EnzymeAD/Enzyme ; https://proceedings.neurips.cc/paper/2020/file/9332c513ef44b682e9347822c2e457ac-Paper.pdf
- Futhark: https://futhark-lang.org/docs/prelude/doc/prelude/ad.html ; https://www.futhark-lang.org/publications/sc22-ad.pdf
- Dex: https://github.com/google-research/dex-lang ; https://github.com/google-research/dex-lang/blob/main/examples/tutorial.dx
- DiffTaichi: https://arxiv.org/abs/1910.00935
- Swift: https://forums.swift.org/t/state-of-differentiation-in-swift-6-4-updates/89765 ; https://forums.swift.org/t/differentiable-programming-mega-proposal/28547
- Lean: https://github.com/lecopivo/SciLean ; https://scilean.github.io ; https://leanprover-community.github.io/mathematics_in_lean/C12_Differential_Calculus.html
- Higher-order AD prior art: https://arxiv.org/abs/1611.03416 ; https://arxiv.org/abs/2101.06757 ; https://arxiv.org/abs/2103.15776 ; https://arxiv.org/abs/2110.00446 ; https://arxiv.org/abs/2307.05738 ; https://www.cambridge.org/core/journals/journal-of-functional-programming/article/perturbation-confusion-in-forward-automatic-differentiation-of-higherorder-functions/A808189A3875A2EDAC6E0D62CF2AD262
- Independent benchmark: https://github.com/gradbench/gradbench ; https://gradben.ch

## 3. Required semantic contract and adversarial test catalogue

These are *proposed exact obligations*, not claims of current behavior. Every test should publish source, exact oracle, expected result, execution backend, mode, dtype, compiler flags, independent checker, rejection semantics and status. Ordinary mathematical differentiability at a point is not the same as differentiability of every primitive on a given trace. Nonsmooth policies or surrogate gradients must be explicitly declared.

### ESK-S01 — perturbation identity and first-class closures

Let D be a derivative operator, S(u)(f)(x)=f(x+u), and D_u S(0) be a returned function-valued derivative. Let h(f)=(D_u S(0))(f), so h(f)(x)=f'(x). Compute h(h(cube))(3)=18. Run variants where the same higher-order derivative object is reused, two objects are constructed separately, construction is moved outside a loop, and evaluation interleaves two captured functions. Also D_x[x D_y(xy)|_{y=2}] at x=3 =6; D_x[x+D_y(xy)|_{y=1}] =2. Counterexample incorrect result 0 (classic return-closure perturbation confusion) or anomalous cross-call contamination. A distinct creation-time tag does not prove safety if the derivative operation returns functions that are subsequently reused. Use published 2019 JFP fixture and generated alpha-renamings, eta expansion and closure nesting. Support is pass only if every semantically valid execution returns exact values and same outputs under refactoring; explicit unsupported mode is honest noncoverage, silently wrong value fails.

### ESK-S02 — arbitrary higher orders, exactness and convention

For f(x)=1/(1-x) at x=1/3, f^{(k)}=k!(3/2)^{k+1}; Taylor coefficient c_k=(3/2)^{k+1}. Validate k=0,1,2,4,8,16,32,64,128 and exact rational normalization, factorial-scaled vs unscaled labels. f(x)=x^3 at 2 must return coefficients (8,12,6,1,0,...) with derivatives (8,12,12,6,0,...). Include big integer cancellation ((2^100+x)^2−(2^100)^2) at x=1, derivative 2^101+2; use exact seed, literals and generic arithmetic, ensure no float coercion. Include a separate inexact transcendental lane (sin, exp) versus high-precision reference; do not conflate exact rational with mathematically exact transcendental.

Compare JAX Jet (factorial_scaled explicit) and repeat grad; PyTorch nested grad and analytic baseline; Julia Taylor/ForwardDiff/Symbolics generic alternatives and exact rational baseline; Futhark nested operators within dtype scope. One pass is not constant cost: naive product Taylor convolution O(k²) scalar ring operations, plus coefficient bit growth and expression evaluation. Publish order-vs-time/memory and rational bit complexity. Truncated series is not an interval remainder certificate.

### ESK-S03 — mixed mode and sparse derivatives

f(x,y)=x³y²+x y+2 at (2,3): gradient (111,50); Hessian [[108,73],[73,16]]; ∂_x²∂_y=72; ∂_x∂_y²=24. For seed v=(2,-1), H v=(143,130). Verify forward-over-reverse, reverse-over-forward, Taylor/reverse compositions and mixed partial symmetry only under smoothness. Add 3D sparse block f(x,y,z)=x²y+z⁴: no xz/yz edges; verify exact structural zeros vs accidental zeros at x=0. Do not assume Hessian symmetry across nonsmooth branches. Scalable sparse benchmark should include fill-in and cross-check random-vector HVP, not materialize dense Hessian for one tool and use HVP for another.

### ESK-S04 — branch, recursion and state

Piecewise f(x)=x² for x>0 else 3x; at ±2 derivatives 4 and 3 respectively, x=0 nondifferentiable. State explicit one-sided/undefined policy; return derivative of chosen branch only if labeled trace derivative. Dynamic pure loop: while s<10, s←2s, start x. At x=3 final12 and derivative4; x=6 final12 and derivative2; breakpoint x=5 discontinuity (actual f(5)=10, nearby left approaches20). Test eager, native/JIT dynamic iteration; permitted alternative frozen trip count marked scope change; padded bounded scan with mask valid only under proven bound. JAX structured while forward supported, reverse unsupported per docs, custom derivative or bounded scan possible; PyTorch eager may handle dynamic trace; report direct vs rewritten, not impossible. Tail recursion, mutually recursive finite computation, same trace exact gradients, stack/heap behavior and nontermination timeout need separate checks.

Mutation fixture: local pair of aliases to same mutable slot initially x, modify one to x², output other*x; at x=2 derivative12. Compare value semantics rewrite and native alias semantics deliberately; do not treat external I/O or nondeterministic mutation as ordinary pure differentiable math. Require differentiated code to preserve observable primal effect order exactly once, or reject effects or require explicit effect handler. Repeated calls with global state: derivative validity needs snapshot/reset semantics. Concurrent mutations need synchronization/ownership contract, not benchmark luck. Include controlled PRNG, fixed seeds, and pathwise vs score-function estimator (not ordinary exact AD).

### ESK-S05 — partiality, singularities, and symbolic domain

(x²−1)/(x−1) equals x+1 only off x=1; symbolic simplification must retain guard or explicitly say continuous extension. 0*(1/x) at x=0 undefined in ordinary real arithmetic, not zero. Log(x) on negative domain invalid real; declare complex branch conventions. norm(x)^2 as composed norm then square is mathematically smooth at 0 with gradient zero, but primitive norm derivative undefined there; comparator ForwardDiff documents NaN case. Test with fused dot(x,x) mathematically equal; compiler rewrite can improve derivative only if domain semantics valid. For real function |z|² with z=x+iy, gradient in real coordinates (2x,2y); at z=1+2i it is (2,4), not holomorphic derivative. Specify complex AD convention, cotangent encoding, and account for factor-of-two. Exact algebra oracle should retain denominator guard, compare values under valid substitutions, reject or label simplification at excluded points.

### ESK-S06 — implicit differentiation, solver and error contracts

For F(y,a)=y²−a, positive solution at a=4: y=2, y'=1/4, y''=−1/32. Compare unrolled Newton finite-iteration derivative to mathematical implicit derivative under tolerances; they are different objects. At a=0 the noninvertible F_y invalidates IFT; at a<0 no positive real solution. For vector linear system A(a)=diag(a,2), b=(1,4), a=2, solution (1/2,2), derivative (-1/4,0). General derivative d y=A^-1(db−dA·y). Adjoint v from A^T v=c, objective c^T y; compare forward/adjoint. Require residual norm, conditioning proxy, convergence/failure status; derivative error at ill-conditioned system not assessed by residual alone. JAX custom linear solve/root and SciML sensitivity are strong baselines; a custom derivative is justified for stable mathematics, not inherently inferior.

ODE y'=a y, y(0)=1, y(T)=exp(aT), ∂a y=T exp(aT), second T² exp(aT). Compare discrete AD through fixed integrator to its own differentiated discrete map versus analytic solution at tolerance; continuous adjoint and discrete adjoint are different under integration error. Event y reaches2 for a>0, event time log(2)/a, derivative −log(2)/a²; event-time differentiation and grazing singularity need explicit treatment. Stiff/nonstiff ensemble, interpolation, checkpointed vs full tape, event resets, solver error. Proposed numerical gate normalized error ≤ prescribed tolerance derived from mesh/solver convergence; no universal precision threshold on unstable inputs.

### ESK-S07 — geometry, quantum and physically meaningful invariants

Normalized qubit ψ(θ,φ)=(cos(θ/2),e^{iφ}sin(θ/2)), quantum geometric tensor Q_{ij}=⟨∂iψ|(I−|ψ⟩⟨ψ|)|∂jψ⟩. Re(Q)=diag(1/4,sin²θ/4), Q_{θφ}=i sin θ/4 in stated convention. Berry curvature sign convention must be declared (e.g. −2 Im Q for A=i⟨ψ|dψ⟩). At θ=π/2, g=diag(1/4,1/4), Im Qθφ=1/4. Test θ=0,π rank deficiency, smooth gauge transformation ψ↦e^{iχ(θ,φ)}ψ invariance, finite-difference check away from coordinate singularities, exact algebraic states where possible. Natural gradient solve g v=∇L requires invertible metric or declared damping/pseudoinverse; reparameterization covariance is local for undamped infinitesimal vector, finite update and λI damping generally not invariant. Compare Riemannian libraries and JAX/PyTorch autodiff complex rules with same projective convention; no physical quantum speedup claim based on classical simulation.

Tensor contractions: axis identity, inner dimensions, complex conjugation, linearity, broadcasting, sparse structure and differentiated tensor-network truncation. Equal extent but wrong physical label must be detectable in proposed typed path. SVD derivative near repeated singular values, phase/gauge choices, rank-cut thresholds require stable observable-based tests and explicit nonsmooth/degenerate failure diagnostics. No claim all higher-order derivatives smooth.

### ESK-S08 — proof-backed validated numerics and symbolic/AD agreement

For f=1/(1-x) on [−1/4,1/4], degree-k geometric polynomial p_k=Σ_{j=0}^k x^j; remainder |x|^{k+1}/|1−x|≤(4/3)4^{−(k+1)}. Exact rational enclosure oracle; test signed endpoints, interval reciprocal crossing zero must reject or return unbounded enclosure. For exp on [−1/2,1/2], Taylor remainder bound e^{1/2}(1/2)^{k+1}/(k+1)!; cannot call float approximation an exact upper bound without directed rounding/rigorous rational bound. Check expression equivalence with symbolic differentiation and interval proof checker, but domain obligations and approximation bounds are separate. Sampled points cannot prove interval enclosure; require arithmetic proof or certified outward rounded primitives. Distinguish theorem in Lean, sound checker implementation, trusted floating hardware, and actual compiler proof.

## 4. Architecture and proof obligations

Build a typed, effect-aware differentiability core with explicit product/sum/function types, shape and axis identity, active/silent parameters, tangent/cotangent structures, exact vs approximate numeric kind, domain obligations, and a resource/alias effect. Derive rules for first order and nested AD as transformations; restrict proof to a well-defined fragment first. Treat returned function-valued derivatives as part of the semantic domain rather than hidden closure implementation detail. Use CHAD and higher-order Taylor correctness as prior art; define simulation of evaluator, JIT/AOT/VM, not assume theorem for whole compiler.

1. Pure typed core semantics: denotational meaning for terminating differentiable terms; structural induction/logical relation on functions and products; primitive derivative axioms.
2. Exact rational ring/field fragment: show coefficient recurrence and normalization produce algebraically exact results under nonzero denominators. Include dynamic overflow/bignum behavior; separate exactness from cost.
3. Reverse linearity and transpose properties: dot(u,Jv)=dot(J^T u,v), reverse tape lifetime and captured dependence.
4. Effect extension: explicit admissible local state, deterministic update trace, alias model, checkpoint recomputation invariants; external nondeterminism only via declared traces or rejection.
5. Approximate floating refinement: precision, error propagation, rounding modes/fast-math restrictions (reassociation changes numerics), reproducible and tolerance modes. Exact theorem cannot establish IEEE concrete execution automatically.
6. Solver/geometry layer: typed domain, singularity diagnostics, residual/conditioning receipts and explicit adjoint strategy.
7. Evidence lowering: attach transform/version/domain evidence to IR; checker compares source semantics to transformed core and backend lowering boundaries. Aim for small independently checked certificates before claiming formal compiler certification. Include negative proof obligations and explicit unsupported cases.

## 5. Benchmark protocol and priorities

- P0 correctness: publish conformance fixture corpus above with exact or best-controlled high-precision oracle and mutation/branch/guard diagnostics. Enforce direct/indirect callable variants and backend/version labels. Initial target: all required cases pass where claimed; no silent fallback, no silent incorrect results. Unknown capabilities remain unknown.
- P1 comparable breadth: implement GradBench public JSON protocol and contribute adapter/benchmarks only after owner approval. Run standard workload+adversarial cases against default current comparator releases with exact lockfiles. DSL restrictions: allow equivalent alternative and label extra code; include eager PyTorch and compiled transforms, JAX Jet and nested grad, Julia/SciML selected algorithm with justified choice, Futhark/Enzyme/Swift subset. Record unsupported/data mismatch separately from slow/fail; all contenders receive equivalent correctness criterion and warmup.
- P2 productivity: report source AST nodes, handwritten derivative rules, setup/compile lines, wrapper/bridge burden, semantic refactor diffs, build/test/dependency setup time; compare independent proficient implementers blind to desired winner. Source length alone is not readability. Study time-to-success and maintenance after changed physics, not generic aesthetics.
- P3 performance: same physical hardware, data layout, dtype/precision, BLAS/kernel vendor/version, worker counts; synchronized GPU timing, cold/warm cache, compile cost, P50/P95 over ≥30 trials or uncertainty where appropriate, peak host/device memory, scaling slopes, exact coefficient bits. Separate algorithmic work from lowering, accelerator capability from language capability, and large-system library availability from toy examples.
- P4 verification: small trusted checker and artifact metadata; public positive and negative proof corpus; one independent source/IR semantic proof with explicit trusted base. Compare theorem-backed NumLeanAD and research CHAD fairly. 
- P5 flagship demonstration: one mixed symbolic–numeric project: constrained quantum state geometry + exact rational small instance + implicit natural gradient + executable backend receipt. A second project scientific inverse problem with event/solver sensitivities. Neither proves universal superiority; choose the win domain from measured Pareto front.

**Go/no-go metric:** a reproducible narrow claim, e.g. "in release X on backend Y, all declared exact/nested closure tests pass and benchmark family F exhibits Z measured advantage over matched tool versions." Claim only that. Stretch target: an independently reproducible Pareto improvement over competing stacks on at least several real workloads (accuracy, time, memory, author effort), no correctness regression. If a comparator wins, record where and prioritize gaps.


# Appendix B. Agent implementation and acceptance queue

81 proposed tasks. Release labels are planning alignment, not a new publication schedule; null effort/owner/runtime results are explicit in JSON. Inspect existing implementations and receipts before undertaking work. Source keys are resolved in Appendix C.

### ESK-001 | P0 | 1.4.1 | Freeze source and release identity

Lane: Assurance. Dependencies: none. Status: proposed, verify existing implementation first.

Acceptance: Single immutable tag/candidate, candidate 1904/1906 discrepancy resolved by actual registered/executed CTest inventory, compiler/driver/build/archive hashes bound; historical dates remain separate. No required skip or cancelled job accepted.

Negative control: No hidden fallback; freeze reference before modifications. Sources: public-release, candidate, ladder.

### ESK-002 | P0 | 1.4.1 | Build authoritative capability/receipt manifest

Lane: Assurance. Dependencies: ESK-001. Status: proposed, verify existing implementation first.

Acceptance: Every advertised operation x mode x shape x dtype x backend x physical target row has status, source artifact and independent oracle or explicit missing; same manifest drives docs and status, count unique tests not output strings.

Negative control: Schema mutation: wrong head/device, duplicate ID, unexpected skip and mock output rejected. Sources: candidate, roadmap, adr67.

### ESK-003 | P0 | 1.4.1 | Cold embedding SDK and ABI rollback

Lane: SDK. Dependencies: ESK-001. Status: proposed, verify existing implementation first.

Acceptance: Clean unpacked CMake/pkg-config C/Fortran consumer on x86/ARM Linux/macOS/Windows advertised cells; default ABI v2 and rollback, misdeclared layouts refused, old artifact policy precise.

Negative control: Cross-ABI ESKB and incompatible checkpoint must fail without corrupting previous artifact. Sources: candidate, ladder, adr67.

### ESK-004 | P0 | 1.4.1 | Rerun exact candidate CI and independent proof scope

Lane: Assurance. Dependencies: ESK-001. Status: proposed, verify existing implementation first.

Acceptance: Reproduce wasm execute-diff, bounded stack test, proof replay; register and run each required target, separate failed/cancelled stage from publishing success.

Negative control: Fail on 0 selected tests; no blanket all-green or fully proven statement from standalone corpus. Sources: public-release, proof, ctest.

### ESK-005 | P0 | 1.4.2 | Repair competitive suite

Lane: Benchmark. Dependencies: ESK-001, ESK-002. Status: proposed, verify existing implementation first.

Acceptance: Same literal arrays and timed computation (matmul vs matmul+reduction), independent output checks; backend and precision actual, identical loop counts/varied input; CPU threads/sync, raw distributions, JAX+compiled torch lanes.

Negative control: Same-sum wrong permutation control; unconsumed output and changed dtype rejected. Sources: bench, fortran, jaxbench, torchrelease.

### ESK-006 | P0 | 1.4.2 | Versioned runner and comparator manifest

Lane: Benchmark. Dependencies: ESK-005. Status: proposed, verify existing implementation first.

Acceptance: Emit complete per-case receipt schema; 5 cold processes and 30 synchronized warm repeats or declared uncertainty; paired random ordering, all failures shown. Separate startup/compile/transfer/steady and RSS/VRAM.

Negative control: Mismatched source/model/dtype/device and status cannot enter winner aggregation. Sources: jaxbench, mlperf, torchrelease.

### ESK-007 | P0 | 1.4.2 | Semantics/refusal corpus

Lane: Language. Dependencies: ESK-002. Status: proposed, verify existing implementation first.

Acceptance: R7RS/closure/eval-order/branch/zero-length/macro/import/tail/continuation/exception/multiple-value golden cases on JIT/AOT/VM/WASM, no unapproved divergence or unsupported result disguised as success.

Negative control: Adversarial scope/alias/refactor and unknown operation errors. Sources: adr67, eshkol-ad.

### ESK-008 | P0 | 1.4.2 | Returned derivative closures and perturbation confusion

Lane: AD. Dependencies: ESK-007. Status: proposed, verify existing implementation first.

Acceptance: Appendix S01 h(h(cube))(3)=18, D_x[x D_y(xy)]=2x; reuse/reentrant/interleave/alpha+eta and nested tensor/mode variants match exact oracle.

Negative control: Cross-call contamination or reused label cannot pass; incorrect 0 negative control. Sources: nested, semantics-prior, jaxjet.

### ESK-009 | P0 | 1.4.3 | Exact Taylor and factorial conventions

Lane: AD. Dependencies: ESK-008. Status: proposed, verify existing implementation first.

Acceptance: Orders0..128 rational geometric series exact, x^3 coefficients vs derivatives, 2^100 cancellation; cost/bit growth curves; separately transcendental high-precision lane.

Negative control: Reject silent f64 demotion and mis-scaled coefficient factorial. Sources: eshkol-ad, jaxjet.

### ESK-010 | P0 | 1.4.2 | Mixed-mode tensor/complex AD coverage

Lane: AD. Dependencies: ESK-008. Status: proposed, verify existing implementation first.

Acceptance: Analytic Hessian and HVP Appendix S03, adjoint dot identity; broadcast, axes/zero dims/strides, sparse structural zeros, complex explicit Wirtinger convention and custom rules.

Negative control: Tie/degeneracy and invalid complex analytic assumptions diagnosed; compare strongest JAX/Torch mode. Sources: jaxad, torchfunc, nested.

### ESK-011 | P0 | 1.4.2 | Ownership/effects/donation and exception safety

Lane: Memory. Dependencies: ESK-007. Status: proposed, verify existing implementation first.

Acceptance: Alias range identity, resource lifetimes, escape, continuations/reentry, managed opt-in only, deterministic domain no collector participation; native resource cycles and async delete exactly once.

Negative control: Ignored mutation or duplicate effect on remat, use-after-donation, invalid region copy fail. Sources: adr67, jaxrefs, jaxcallback.

### ESK-012 | P0 | 1.4.3 | Verified numerics and domain errors

Lane: Numerics. Dependencies: ESK-009, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Exact rational/tower policy, interval reciprocal zero/asymptote/NaN signed zeros, outward rounded Taylor geometric remainder, independent witness checker and negative cases; no sampled bound masquerade.

Negative control: Approximate interval containing sample but excluding endpoint rejected. Sources: semantics-prior, roadmap.

### ESK-013 | P0 | 1.4.5 | Fix S0/S1 current gate identity and SKIP semantics

Lane: Device. Dependencies: ESK-001, ESK-002. Status: proposed, verify existing implementation first.

Acceptance: Stable actual test names incl all loader variants, --no-tests=error and expected executed count, actual device/plugin + output; explicit REQUIRED_SKIPPED fails; inventory-only never qualification.

Negative control: Empty test pattern/missing plugin/CPU fallback wrong module/corrupt receipt refused. Sources: gate, ctest, pjrt.

### ESK-014 | P0 | 1.4.5 | Build and pin XLA/PJRT/StableHLO artifact

Lane: Device. Dependencies: ESK-013, ESK-003. Status: proposed, verify existing implementation first.

Acceptance: S0 reproducible build with pinned LLVM/StableHLO version and pinned portable serialization; actual installed/driver/plugin versions; forward/back import reference and incompatible custom-call refusal.

Negative control: Wrong dylib ABI, version incompatibility, malformed HLO and unverified custom calls refused. Sources: gate, stablehlo, pjrt.

### ESK-015 | P0 | 1.4.5 | CPU PJRT and actual hardware roundtrip

Lane: Device. Dependencies: ESK-014. Status: proposed, verify existing implementation first.

Acceptance: Compile known arithmetic then actual execution output oracle on CPU plugin separate from actual target GPU/TPU; receipt event timestamps, copies & buffers; real device no fallback.

Negative control: Missing target physical device is blocked not pass; stale output mismatch refuses. Sources: pjrt, gate.

### ESK-016 | P0 | 1.4.5 | Device op classification and coverage

Lane: Device. Dependencies: ESK-014, ESK-007. Status: proposed, verify existing implementation first.

Acceptance: Every builtin explicit host/device/region/refusal; actual eligible ops lowered, shape/dtype/axes/golden arrays; no hidden host compute; signed floor divide, empty reductions, NaNs and tie conventions.

Negative control: Mislabel host computation device triggers receipt failure; independent interpreter oracle. Sources: stablehlo, gate, roadmap.

### ESK-017 | P0 | 1.4.5 | Device gradients and higher-order parity

Lane: Device. Dependencies: ESK-015, ESK-010, ESK-016. Status: proposed, verify existing implementation first.

Acceptance: Golden small tensors, 1st/2nd/3rd mode supported grid, JVP/VJP adjoint and mixed exact analytic refs, differentiate through activated regions; report unsupported high-order cells.

Negative control: Compare native CPU and physical device; zero silent derivative fallback. Sources: jaxad, torchfunc, gate.

### ESK-018 | P0 | 1.4.5 | Mixed-curvature geometric ops on device

Lane: Device. Dependencies: ESK-017, ESK-012. Status: proposed, verify existing implementation first.

Acceptance: Euclidean/spherical/hyperbolic distance and gradients, singular boundaries declared, gauge/invariants preserved, valid normalized outputs and condition bounds vs independent reference.

Negative control: Zero vector/singular metric/truncated precision must not return false finite certificate. Sources: roadmap, semantics-prior.

### ESK-019 | P0 | 1.4.5 | Region formation and effects contract

Lane: Device. Dependencies: ESK-016, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Interprocedural and recursion/if/while, shape-specific partitions with explicit host edges, preserve all observable host effects once; require-device lane checks device execution and transfer count.

Negative control: Stateful operation hoisting/remat duplication, stale guard invalidation fail. Sources: adr67, jaxcontrol, jaxcallback.

### ESK-020 | P0 | 1.4.5 | Dynamic shape/cache correctness & latency

Lane: Device. Dependencies: ESK-019, ESK-014. Status: proposed, verify existing implementation first.

Acceptance: Batch1,7,31,128,511,1024, dynamic/empty/padded mask; correct outputs, bounded LRU, cache key dtype/shape/layout/target flags/effects; compile count and cache bytes pinned.

Negative control: Vary scalar captured value and device version; stale reuse rejected. Sources: jaxshape, stablehlo.

### ESK-021 | P0 | 1.4.5 | Same-backend frontend parity attribution

Lane: Kernels. Dependencies: ESK-015, ESK-016, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Identical serialized StableHLO or diff + same plugin/device/pass flags, from Eshkol/JAX/available torch-XLA; measure frontend/compile/device overhead independently.

Negative control: Do not attribute same HLO kernel time to language win; synchronize results. Sources: jaxbench, pjrt, stablehlo.

### ESK-022 | P1 | 1.4.5 | Immutable DAXPY and legal buffer reuse

Lane: Kernels. Dependencies: ESK-021, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Matched 1M elements 50 iterations output full checksum+array, same bytes vs idiomatic and same-library optimized lane; alias proof and memory pressure, separate result allocation and fused AXPY.

Negative control: Aliased/overlapping/escaped view must preserve correct observable behavior. Sources: fortran, adr67, mlir.

### ESK-023 | P0 | 1.4.5 | Dense GEMM/GEMV/batch/transposes

Lane: Kernels. Dependencies: ESK-021. Status: proposed, verify existing implementation first.

Acceptance: M,N,K 64/256/1024/4096 and odd shapes, equal dtype/layout, vendor BLAS and tuned Pallas/Inductor/Triton; p95 and useful FLOP/s, no >5% designated optimized-regression target; matched CI.

Negative control: Wrong transpose or float/TF32 precision disqualifies. Sources: jaxpallas, torchrelease, triton.

### ESK-024 | P0 | 1.4.5 | Fusion and reductions

Lane: Kernels. Dependencies: ESK-023, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: RMSNorm, bias+GELU, softmax stable extreme logits/all-mask contract, scan/conv/FFT/sparse gather, launch/bytes/occupancy and accuracy; deterministic and fast modes separate.

Negative control: NaN/all-invalid masked policy mismatch or incorrect mutation invalidates result. Sources: jaxpallas, mlir, torchrelease.

### ESK-025 | P0 | 1.4.5 | BF16/FP16 mixed-precision bound and quality

Lane: Numerics. Dependencies: ESK-017, ESK-024. Status: proposed, verify existing implementation first.

Acceptance: Explicit weight/accumulator/master/optimizer dtypes, layer and step parity, overflow/nonfinite/loss scale, compare same numerical distribution incl BF16 and FP16 hardware support; no silent FP32 execution.

Negative control: Low precision drift beyond case bound or loss target fails; FP8 separate optional after. Sources: roadmap, torchrelease.

### ESK-026 | P0 | 1.4.4 | Native checkpoint format and validation

Lane: Checkpoint. Dependencies: ESK-003, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Stable tensor and optimizer names, dtype/shape/alias/hash metadata, RNG/step/cursor, atomic commit, source and model revision; bit-exact input weights incl signed zero/NaN payload.

Negative control: Corrupted/truncated/missing shard/duplicate/offset/unsupported schema refused. Sources: ladder, dcp, safetensors.

### ESK-027 | P0 | 1.4.4 | DLPack/Arrow/Fortran SDK lifetime/strides

Lane: Interop. Dependencies: ESK-003, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Same supported physical storage, exactly-once deleter, stream synchronization, negative/strided/read-only ownership, copy=False fails if incompat, parent destroyed before child; no gradient implicit transport.

Negative control: Double consumption, freed memory, mismatch or cross-device no-copy refusal. Sources: dlpack, arrow, adr67.

### ESK-028 | P1 | 1.4.4 | Safe model ingestion and external export contract

Lane: Interop. Dependencies: ESK-026, ESK-027. Status: proposed, verify existing implementation first.

Acceptance: Safetensors and supported checkpoint/config/tokenizer; exact payload and alias map, explicit unsupported dtype/ops; exported named input signature dynamic dims/opset plus clean external consumer parity; export timetable W5 owner decision.

Negative control: Unsupported custom op cannot silently replace; artifact/revision mismatch rejected. Sources: safetensors, onnx, savedmodel.

### ESK-029 | P0 | 1.4.4 | Streaming deterministic sampler and restart

Lane: Data. Dependencies: ESK-026. Status: proposed, verify existing implementation first.

Acceptance: 10003 IDs, 1/2/4 workers/ranks,3 epochs, restart3181 exact membership+order declared; partial batch, corrupt row, backpressure, prefetch and packed lengths; check dataset hashes and throughput.

Negative control: Duplicated item with same count caught, cursor/seed mixed checkpoint invalid. Sources: data, ray.

### ESK-030 | P0 | 1.4.5 | Full train step reference and optimizer state

Lane: Training. Dependencies: ESK-017, ESK-025, ESK-026, ESK-029. Status: proposed, verify existing implementation first.

Acceptance: Identical parameters, seeds/data, gradient clip/accumulation/AdamW master and moments; known tiny model 1,10,20 steps matched loss/grads/updates, actual device kernel, no parameter group reorder.

Negative control: Omitting moments or swapping tied storage fails replay. Sources: roadmap, torchfunc, dcp.

### ESK-031 | P0 | 1.4.5 | Activation memory and optimizer variants

Lane: Training. Dependencies: ESK-030, ESK-024. Status: proposed, verify existing implementation first.

Acceptance: Checkpoint/remat vs retained tape same math, optimizer SGD/momentum/AdamW etc distinct, measured allocated/reserved/RSS, step time, no duplicate effects; choose per-workload memory target.

Negative control: Verify replay exact/stochastic RNG restore, not only final loss. Sources: jaxad, torchfunc, dcp.

### ESK-032 | P0 | 1.4.5 | Typed placements/collectives physical 2-device

Lane: Distributed. Dependencies: ESK-030, ESK-015. Status: proposed, verify existing implementation first.

Acceptance: Logical mesh replicate/shard/partial, allreduce/reduce-scatter/allgather, partition result and gradient to single-rank oracle; actual physical placement/bytes and error propagation.

Negative control: Nondivisible shape/empty rank/collective mismatch must not silently hang. Sources: jaxshard, fsdp, shardy.

### ESK-033 | P0 | 1.4.5 | DP/TP/PP/EP/sequence planner

Lane: Distributed. Dependencies: ESK-032, ESK-031. Status: proposed, verify existing implementation first.

Acceptance: 12-layer d768 heads12 ff3072 vocab32k, seq512/2048 and 8 expert/top2 fixture; fixed global batch, 2/4/8 same accelerators; target ≥75% strong efficiency if fits, then 85% roadmap; no >10% regression vs tuned selected baseline.

Negative control: Separate weak scaling; empty and skewed experts, rank timeout and unused params. Sources: fsdp, zero, jaxshard.

### ESK-034 | P0 | 1.4.5 | Sharded atomic restart and model/checkpoint pair

Lane: Distributed. Dependencies: ESK-032, ESK-026, ESK-029. Status: proposed, verify existing implementation first.

Acceptance: 2→4→1 rank reassemble correct logical name, atomic model+state, kill mid-write and update, exact next20 same topology and well-defined tolerance otherwise.

Negative control: Corrupt shard, crash before commit, restart duplicate step or stale model refused. Sources: dcp, ladder.

### ESK-035 | P0 | 1.4.5 | Real geometric model end-to-end train and infer

Lane: Training. Dependencies: ESK-030, ESK-033, ESK-034, ESK-018, ESK-019, ESK-020. Status: proposed, verify existing implementation first.

Acceptance: Current canonical model requirement run on actual target; same model/data/quality, traces, step and inference, robust save/resume; no mock/CPU substitution; publish scoped receipt after approval.

Negative control: If unavailable target device/production model evidence, required gate remains blocked. Sources: roadmap, gate, mlperf.

### ESK-036 | P1 | 1.4.5 | Model-level matched time to quality

Lane: Training. Dependencies: ESK-035, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: 12M→100M→~0.5B open or educational model tiers conditional, 3 seeds, identical batch/dtype/optimizer, held out quality, matched JAX MaxText/torch optimized; report all cells, target ≥10% time-to-quality or ≥20% memory on selected target.

Negative control: If baseline quality differs no performance win; separate model compression. Sources: maxtext, mlperf, torchrelease.

### ESK-037 | P0 | 1.4.2 | ADR0067 P0 production HIR→ESKB and truthfulness

Lane: MIR. Dependencies: ESK-007, ESK-003. Status: proposed, verify existing implementation first.

Acceptance: Actual production VM executes emitted bytecode, no mini-interpreter proxy; eliminate silent value fallback; verified semantics/aliases and source-located refusal, preserve previous compiler behavior.

Negative control: Truthiness, broad noalias, unsupported lowering negative controls. Sources: adr67, adr66.

### ESK-038 | P1 | 1.4.x | ADR0067 P1 truly LLVM-free hosted core

Lane: MIR. Dependencies: ESK-037, ESK-003. Status: proposed, verify existing implementation first.

Acceptance: Cold Linux/macOS/Windows and browser required subset no LLVM dev packages; driver/SDK sizes, no undeclared dependency; existing optional optimized native lane unchanged.

Negative control: No stubs passing, no mandatory LLVM transitively; explicit uncovered Windows cells. Sources: adr67.

### ESK-039 | P1 | 1.4.x | ADR0067 P2 executable MIR+universal call ABI

Lane: MIR. Dependencies: ESK-038, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Verifier CFG/invoke/tailcall/result counts, lifetime/effect constraints, W6 typed kernel boundary and serialization; check old ABI consumers and invalid IR falsifiers.

Negative control: Wide call layout, multi-value and reentry malformed IR refused. Sources: adr67, adr66.

### ESK-040 | P1 | 1.4.x+ | ADR0067 P3 one frontend

Lane: MIR. Dependencies: ESK-039, ESK-007. Status: proposed, verify existing implementation first.

Acceptance: Shared source binding/expansion/type records through hosted VM, browser eval and native; independent oracle outputs/refusals across 12 behavioral dimensions.

Negative control: Cross-engine parser divergence and macro hygiene countercases. Sources: adr67.

### ESK-041 | P1 | 1.4.x+ | ADR0067 P4 C11 AOT portable backend

Lane: MIR. Dependencies: ESK-040, ESK-003. Status: proposed, verify existing implementation first.

Acceptance: Native binaries from MIR GCC/Clang/MSVC where supported, tailcalls/FFI/runtime errors parity, no LLVM-required; measure within 20% of LLVM scalar workloads initially.

Negative control: Unspecified evaluation order or unsafe alias optimization rejected. Sources: adr67.

### ESK-042 | P1 | 1.5.x+ | ADR0067 P5 interactive/debug/conditions compiler service

Lane: MIR. Dependencies: ESK-041, ESK-026. Status: proposed, verify existing implementation first.

Acceptance: Logical activation frames, safe points, versioned hot redefinition, dynamic binds/restarts, reconstruct live locals/cleanup; session quiescent snapshot then suspended VM, no raw handle serialization.

Negative control: Hot redefine closure and CLOS method, restart/unwind cleanup, stale snapshot refusal. Sources: adr67.

### ESK-043 | P1 | 1.5.x+ | ADR0067 P6 baseline JIT and LLVM optional plugin

Lane: MIR. Dependencies: ESK-042, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Opcode spec drives interpreter/verifier/disasm, warmed quickened/C&P measured speed, exact deopt/stack maps, optional out-of-proc LLVM path, reproducible compiler plugin ABI.

Negative control: No leaked LLVM C++ objects across ABI, deopt policy; optimized tensor regression ≤5% goal. Sources: adr67.

### ESK-044 | P1 | 1.5.x+ | ADR0067 P7 managed opt-in not default

Lane: Memory. Dependencies: ESK-043, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Persistent cyclic/HAMT multi-hour memory and `no-gc` code no collector participation, shared/region→managed root rules, tensor buffer lifetimes, deterministic latency and bound.

Negative control: Dangling short-lived ref, failed collector root, no-gc hidden collection fail. Sources: adr67.

### ESK-045 | P2 | 1.5.x+ | ADR0067 P8 Common Lisp lane

Lane: Dialects. Dependencies: ESK-044, ESK-040. Status: proposed, verify existing implementation first.

Acceptance: Measured PAIP upstream .lisp corpus (separate educational port), packages/readtables/Lisp-2, CLOS multiple dispatch/call-next/restarts, cross-dialect nil/#f distinct, explicit compatibility scope.

Negative control: Diamond precedence, method replacement, inconsistent class hierarchy, NIL truth and multiple values. Sources: adr67, paip.

### ESK-046 | P2 | 1.5.x+ | ADR0067 P9 Clojure

Lane: Dialects. Dependencies: ESK-045. Status: proposed, verify existing implementation first.

Acceptance: HAMT persistent map/vector/protocol/transducer, Var scopes, host boundary declared; repeat real package corpus with version/semantics/unsupported grid.

Negative control: False/nil distinct from Scheme; captured vars, protocol changes and alias tests. Sources: adr67.

### ESK-047 | P2 | 1.5.x+ | ADR0067 P10 Racket syntax

Lane: Dialects. Dependencies: ESK-046. Status: proposed, verify existing implementation first.

Acceptance: Phase-aware module/syntax-case and syntax-parse scope, hygienic macro and extension #lang, upstream reference subset.

Negative control: Phase binding capture/unknown form explicitly refused rather than emulated incorrectly. Sources: adr67.

### ESK-048 | P2 | 1.6+ | ADR0067 P11 custom optimized backend only where justified

Lane: MIR. Dependencies: ESK-047, ESK-043, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Selective ISA emitters and self-host deterministic stage comparison, tune against optimized LLVM/vendor; no regression in parity, restore optional backend if slower.

Negative control: No unconditional LLVM removal if slower; report toolchain+bootstrap proof limits. Sources: adr67.

### ESK-049 | P0 | 1.5.0 | Native mesh exact vs fast W6

Lane: Distributed. Dependencies: ESK-035, ESK-034. Status: proposed, verify existing implementation first.

Acceptance: Native exact accumulator with defined overflow/nonfinite/rounding contract, same output across 2/4/8 ranks and ordered proofs, fast collectives separately benchmark; no fake heterogeneous NCCL equivalence.

Negative control: Reorder/cancel/missing rank/overflow must refuse or documented fallback. Sources: roadmap, ladder, jaxshard.

### ESK-050 | P0 | 1.5.0 | Define and bind v1.5 release oracle (not final sign-off)

Lane: Assurance. Dependencies: ESK-002. Status: proposed, verify existing implementation first.

Acceptance: Replace placeholder and bind all v1.5 features to independent mandatory producer/criteria, source and comparable receipt schema; specify native mesh, DBSP GA, assurance and public workflow gates. Actual publication gate separate ESK-081.

Negative control: No inherited SICP smoke or placeholder treated as v1.5 acceptance. Sources: ladder, roadmap.

### ESK-051 | P0 | 1.5.0 | DBSP batch-equivalent GA and differentiable logic seam

Lane: Reasoning. Dependencies: ESK-050, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Insertion/retraction/update, stale query invalidation, world/revision proof receipts, exact fixed-point oracle and gradients only on coherent declared continuous score; compare batch cost and structured alternative.

Negative control: Prove same answer/lineage under edits; score cannot substitute proof. Sources: roadmap, adr67.

### ESK-052 | P1 | 1.5.1 | Resident A/B session bounded steady state

Lane: Resident. Dependencies: ESK-051, ESK-026. Status: proposed, verify existing implementation first.

Acceptance: Quiescent checkpoint, warm 10k updates, allocation counters/RSS p95/p99 and exact batch equivalence; no duplicate committed deltas; bounded session rebuild and restart.

Negative control: Crash between record/commit, stale revision and leaked region catch. Sources: roadmap, adr67.

### ESK-053 | P1 | 1.6/1.6.1 | Staged AD ABI and static scratch

Lane: AD. Dependencies: ESK-039, ESK-051, ESK-031. Status: proposed, verify existing implementation first.

Acceptance: Primitive table/cotangent/layout/error status, active parameter and multi-mode transforms above codegen; exact golden, dense tensor tape O(operator count) scoped, plan allocations/checkpoints.

Negative control: Nondiff active effect/alias incompatible operation refuses, trace invalidation tests. Sources: roadmap, adr66.

### ESK-054 | P2 | 1.6+ | Multi-host distributed staged graphs

Lane: Distributed. Dependencies: ESK-049, ESK-053. Status: proposed, verify existing implementation first.

Acceptance: 2 nodes+actual device topology, sharding/collectives and checkpoint/restore, network bytes/idle, same quality; native and vendor lane separate.

Negative control: Timeout/retry/reshard with atomically committed step semantics. Sources: roadmap, shardy, fsdp.

### ESK-055 | P2 | 1.7+ | Recursive IVM/staged optimizer/synthesis

Lane: Reasoning. Dependencies: ESK-052, ESK-053. Status: proposed, verify existing implementation first.

Acceptance: Finite recursive updates vs independent batch, proofs/negative guards, learned rank separate, exact constraints and candidate provenance; explicit termination bounds.

Negative control: Cycles/deletion/stale proof and false witness checks. Sources: roadmap, adr66.

### ESK-056 | P2 | 1.8+ | core.memory Z-set and recurrent AD

Lane: Resident. Dependencies: ESK-055, ESK-044. Status: proposed, verify existing implementation first.

Acceptance: Resident time chain, repeated update/resume and resource/trace invariants, actual bound and stress; race/cancel/alias semantics with native I/O and platform backend.

Negative control: No claim fully deterministic across unmanaged effects. Sources: roadmap, adr67.

### ESK-057 | P2 | 1.8.1 | Closed-world WPO and fault tolerance

Lane: Compiler. Dependencies: ESK-056, ESK-053, ESK-043. Status: proposed, verify existing implementation first.

Acceptance: Sealed graph compile and live version invalidation separate; profile and PGO/WPO effect, optimize ownership reuse, compare same task restart with old optimizer+data.

Negative control: Stale specialization or replay divergence fail. Sources: roadmap, adr67.

### ESK-058 | P2 | 1.9–2.0 | IncrementalizePass, proof/effect type and unified differentiate

Lane: Math foundations. Dependencies: ESK-055, ESK-053, ESK-057. Status: proposed, verify existing implementation first.

Acceptance: Numeric vs incremental semantics declared, first-order and high-order proofs for restricted core, engine simulation obligations, native mesh/geometry and quantum linear resource checks; v2 10k steps/admission/≥80% BLAS and ≥85% 8-device roadmap goals.

Negative control: No proof of all runtime from finite theorem corpus; explicit unchecked behavior. Sources: adr66, roadmap, proof.

### ESK-059 | P1 | 1.4.3+ | Stable numerical library reference grid

Lane: Science. Dependencies: ESK-012, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: LU pivot, QR/SVD repeated eigenvalues, Cholesky indefinite, sparse COO/CSR duplicate indices, FFT inverse and complex convention; condition/residual, high precision reference and time/error.

Negative control: Ill-conditioned result with small residual not automatically accurate. Sources: sciml, semantics-prior.

### ESK-060 | P1 | 1.4.3+ | Adaptive/stiff ODE and implicit solve sensitivities

Lane: Science. Dependencies: ESK-059, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Robertson mass/positivity, exponential event log(2)/a analytic gradient, Lotka-Volterra sensitivity, implicit root/linear solve; work–precision and failed-step semantics vs same method.

Negative control: Singular root/event grazing and nonconvergence explicit; discrete/continuous derivative not conflated. Sources: sciml, scimlsens.

### ESK-061 | P1 | 1.5+ | F1 certified scientific inverse problem

Lane: Science. Dependencies: ESK-060, ESK-012, ESK-027. Status: proposed, verify existing implementation first.

Acceptance: Known parameter synthetic and controlled noise, solve at fixed tolerance, residual/condition and enclosure receipt, matched Julia/Reactant and JAX/PyTorch solver alternatives; author effort and time-to-target.

Negative control: False interval witness and bad parameter inference independently rejected. Sources: sciml, reactant, semantics-prior.

### ESK-062 | P1 | 1.5+ | F3 quantum geometric hybrid fixture

Lane: Quantum. Dependencies: ESK-010, ESK-059, ESK-027. Status: proposed, verify existing implementation first.

Acceptance: Qubit analytic QGT/gauge/rank, Bell/GHZ simulator tests, 4–12q VQE same ansatz/shot budget; QGTL/Moonlab existing public integrations; actual physical QPU separate approval.

Negative control: Gauge phase not observable output; shot noise confidence, rank deficiency, nonunitary circuit refusal. Sources: aer, qasm, roadmap.

### ESK-063 | P1 | 1.4.2+ | F4 actual posted-source parity vs PyTorch and JAX

Lane: Research demo. Dependencies: ESK-006, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Obtain exact user and reference implementations; same inputs, logits/loss/grad/AdamW/state and tensor normalization; source bytes/AST/imports; synthetic oracle check, then real Eshkol native runtime.

Negative control: Causal mask, state-reset, scaling and optimizer drift negative cases. Sources: retnet, ngpt, jaxad, torchfunc.

### ESK-064 | P1 | 1.4.5+ | F4 architecture scale and quality case

Lane: Research demo. Dependencies: ESK-063, ESK-035, ESK-036. Status: proposed, verify existing implementation first.

Acceptance: Widths64/160, layers2/6,seq128..32k, then admitted model tiers same corpora/splits and bits/byte quality, 3 seeds; CPU+device traces; wrapper-vs-direct cost. No giant-model claim from toy.

Negative control: Different slot behavior, optimizer updates or context policy invalidates paired timing. Sources: retnet, ngpt, mlperf.

### ESK-065 | P1 | 1.5.0+ | F2 proof-carrying differentiable program construction

Lane: Reasoning. Dependencies: ESK-051, ESK-012, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Finite exact rule/inference/constraint, discrete checked proof vs continuous scoring, compare Prolog/SMT+AD and Julia/Lean; identity-safe updates, proof output and independent checker.

Negative control: Stochastic score vs probability vs entailment never conflated; invalid witness rejected. Sources: roadmap, semantics-prior, paip.

### ESK-066 | P1 | 1.5.1+ | F5 durable updated agent workflow

Lane: Resident. Dependencies: ESK-052, ESK-042, ESK-065. Status: proposed, verify existing implementation first.

Acceptance: Single fact changes, incremental vs batch exact, quiescent checkpoint/replay, no duplicate effect, bounded latency RSS and memory; public educational workflow rather than private stack claim.

Negative control: Stale world answer or missed update fails; no global success based on local run. Sources: roadmap, adr67.

### ESK-067 | P1 | 1.4.4+ | F6 portable scientific artifact

Lane: Education/SDK. Dependencies: ESK-003, ESK-027, ESK-061. Status: proposed, verify existing implementation first.

Acceptance: Same result native AOT/VM/WASM+C11 if available, external C/Python SDK user and browser user without framework setup, source+inputs receipts, reproducible cold start.

Negative control: Fresh account/env 20min target unassisted; explicitly surface unsupported runtime. Sources: adr67, ladder.

### ESK-068 | P0 | 1.4.4+ | Package lockfile, source reproducibility and dev workflow

Lane: Tooling. Dependencies: ESK-003, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Clean install on advertised OS/arch, lock + ABI/header/runtime, package resolver/offline and docs source; CLI test/fmt/doc/check/lint/lsp, formatter idempotence and debugger source spans.

Negative control: Tampered lock, dependency ABI mismatch, diagnostics drift and stale help refused. Sources: adr67, renv.

### ESK-069 | P1 | 1.5+ | Selenite-style stateless native inference adapter

Lane: Serving. Dependencies: ESK-028, ESK-030. Status: proposed, verify existing implementation first.

Acceptance: Open-weight model/tokenizer/version, queue/backpressure, streaming contract, cancellation, model/revision isolation, health/readiness and measured error; existing optimized backend first.

Negative control: Wrong cache revision/cancelled request leak or duplicate response invalidates. Sources: vllm, sglang, ray.

### ESK-070 | P1 | 1.5+ | Serving matched goodput and performance

Lane: Serving. Dependencies: ESK-069, ESK-024, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Same model/precision+scheduler flags, batches1/8/32/64/128, fixed prompt lengths/prefix, p50/95/99 TTFT TPOT and SLO quality, costs+idle/errors/retries; target ≥20% goodput or cost improvement on selected lane.

Negative control: Quality drift, uncounted failed requests or different speculative setting invalidates. Sources: vllm, sglang, mlperf.

### ESK-071 | P2 | 1.5+ | Native scheduler/kernel specialization and restart

Lane: Serving. Dependencies: ESK-070, ESK-034. Status: proposed, verify existing implementation first.

Acceptance: KV and prefix identity adapter/model/revision, pinned draft+target speculative distribution, cache/cancel and E2EL; compare production tuned optimized lane and explicit treatment gains.

Negative control: Cross-tenant/adapter cache mismatch, duplicated queued work; no claim security certification. Sources: vllm, sglang, ray.

### ESK-072 | P1 | 1.5+ | Data science end-to-end Arrow/NumPy/R/RAPIDS

Lane: Interop. Dependencies: ESK-027, ESK-029. Status: proposed, verify existing implementation first.

Acceptance: CSV/Parquet null and joins/group order→Arrow tensor→train, same data; include I/O+copy time, device flags, reproducible R/py boundary and explicit fallback.

Negative control: Missing null/strided/malformed column/host fallback status checked. Sources: arrow, rapids, renv.

### ESK-073 | P1 | 1.4.4+ | GradBench adapter and public independent cases

Lane: Benchmarks. Dependencies: ESK-006, ESK-008, ESK-010. Status: proposed, verify existing implementation first.

Acceptance: Exact locked competitor adapter and supported family, compile/run/gradient ratios, all unsupported explicit, no public submission without approval; external reproducer.

Negative control: Equal problem and derivative definition; no double-counted work. Sources: gradbench, semantics-prior.

### ESK-074 | P1 | 1.5+ | End-to-end deploy and orchestration boundary

Lane: Deployment. Dependencies: ESK-067, ESK-069. Status: proposed, verify existing implementation first.

Acceptance: Stable service signature/artifact, cold readiness, retry/cancel, storage and hardware/resource manifests; adapter to Ray/Slurm before replacing; receipt for task-level peer simulation.

Negative control: Kill worker & retry no duplicate committed work, full-store recovery, separate synchronized training. Sources: ray, savedmodel, adr67.

### ESK-075 | P0 | All | Independent adversarial review and comparative publication gate

Lane: Assurance. Dependencies: ESK-002, ESK-006. Status: proposed, verify existing implementation first.

Acceptance: Cross-cutting policy: independent reviewer validates claim-specific prerequisite task closure and complete paired panel, revisits failure/unsupported, corrects blockers and reruns. Exact PDF/MD and schema/README/checksum archive, no private internals. No publication on this task alone; ESK-076..081 enforce publication fences separately.

Negative control: Without independent adequate check withhold performance claim; approval required before public posting. Sources: public-release, mlperf, roadmap.

### ESK-076 | P0 | 1.4.1 | Authorize v1.4.1 publication only on qualified artifact

Lane: Release fence. Dependencies: ESK-001, ESK-002, ESK-003, ESK-004. Status: proposed, verify existing implementation first.

Acceptance: Frozen release exact required source-bound tests and archive consumers pass incl ABI/rollback; docs counts synced and release approval recorded; no public publication from this task.

Negative control: Missing or changed artifact blocks fence. Sources: candidate, ladder, public-release.

### ESK-077 | P0 | 1.4.2 | Authorize correctness release only after v1.4.1

Lane: Release fence. Dependencies: ESK-076, ESK-007, ESK-008, ESK-010, ESK-011. Status: proposed, verify existing implementation first.

Acceptance: Required parser/dynamic/control/macro/tensor parity and explicit refusals on frozen core, no critical compiler semantic divergence; candidate evidence repeated on artifact.

Negative control: Unqualified mode cannot be reported supported. Sources: ladder, roadmap.

### ESK-078 | P0 | 1.4.3 | Authorize exact numerics release only after v1.4.2

Lane: Release fence. Dependencies: ESK-077, ESK-009, ESK-012. Status: proposed, verify existing implementation first.

Acceptance: Exact/interval/tower and independent enclosure/refusal and lifetime qualification on frozen artifact; not proof based on sampled interval checks.

Negative control: Incorrect remainder or narrowing fails. Sources: ladder, roadmap.

### ESK-079 | P0 | 1.4.4 | Authorize portable/recovery release only after v1.4.3

Lane: Release fence. Dependencies: ESK-078, ESK-026, ESK-027, ESK-029, ESK-068. Status: proposed, verify existing implementation first.

Acceptance: All required portable package/reinstall/upgrade/recovery/cold SDK, engine parity and ownership baselines bound to frozen artifacts. Engineering may overlap.

Negative control: No unverified platform advertised. Sources: ladder, adr67.

### ESK-080 | P0 | 1.4.5 | Authorize accelerate only after v1.4.4

Lane: Release fence. Dependencies: ESK-079, ESK-035, ESK-013, ESK-017, ESK-018, ESK-019, ESK-025, ESK-034. Status: proposed, verify existing implementation first.

Acceptance: Actual required physical hardware, production end-to-end train/infer, gradients, region, shape, BF16, sharding, checkpoint gates all pass exact frozen release; owner publication approval distinct.

Negative control: Inventory PASS or CPU/plugin skip cannot close accelerator release. Sources: ladder, gate, roadmap.

### ESK-081 | P0 | 1.5.0 | Authorize intelligence only after accelerate

Lane: Release fence. Dependencies: ESK-080, ESK-049, ESK-050, ESK-051, ESK-075. Status: proposed, verify existing implementation first.

Acceptance: Native mesh and core.dbsp GA, dedicated actual bound oracle, native product PGO and Noesis-facing required feature gates, exact source/CI/publication receipts, independently reviewed. Actual owner approval only.

Negative control: No placeholder or historical test replaces dedicated real evidence. Sources: ladder, roadmap, adr67.


# Appendix C. Dated public source register for the task ledger

All checked as of 2026-12-28 through exact public sources or public-source workstream; rolling documentation is not a binary pin. Refer to linked version pages and exact execution manifests in new runs. No private checkout or source files are included.

- public-release — [Eshkol release v1.4.0](https://github.com/tsotchke/eshkol/releases/tag/v1.4.0-connection), 2026-12-16. Public immutable release and SDK assets.
- candidate — [Eshkol release record](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/tests/coverage/release_record.json), 967f923 public HEAD. Prepared candidate; source and notes discrepancy.
- ladder — [Eshkol release ladder](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/RELEASE_LADDER.md), 967f923 public HEAD. Release precedence and dated inventory.
- roadmap — [Eshkol roadmap](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/ROADMAP.md), 967f923 public HEAD. Canonical W1–W6 and release decisions.
- adr66 — [Eshkol Core HIR ADR0066](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/design/adr/0066-eshkol-core-sequent-dill-hir.md), 967f923 public HEAD. Accepted architecture plan, not whole compiler certification.
- adr67 — [Executable MIR ADR0067](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/docs/design/adr/0067-executable-mir-llvm-independence-and-lisp-unification.md), 967f923 public HEAD; Dec27. Accepted prospective phases 0–11.
- proof — [Eshkol Verificatum](https://github.com/tsotchke/eshkol/blob/c0a9b99338d44a995c0a310c2e44880a582fbd64/verification/README.md), c0a9b99 tag. Restricted replay profile.
- eshkol-ad — [Tagged AD architecture](https://github.com/tsotchke/eshkol/blob/c0a9b99338d44a995c0a310c2e44880a582fbd64/docs/reference/ad/architecture.md), c0a9b99 tag. Native AD/tensor/VM scope.
- nested — [Eshkol named depth tests](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/tests/ad/nested_depth_matrix_test.esk), 967f923 public HEAD. Source fixtures, not rerun here.
- bench — [Existing competitive suite](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/benchmarks/competitive_suite.py), 967f923 public HEAD. Static source inspection and improvement opportunities.
- fortran — [Fortran results and harness](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/benchmarks/fortran_vs_eshkol/run_bench.sh), 967f923 public HEAD. Published results, not independently executed.
- gate — [XLA stage script](https://github.com/tsotchke/eshkol/blob/967f923051a28e10305dba38d93c863820f30332/scripts/run_xla_gate.sh), 967f923 public HEAD. Static source S0–S1 and SKIP semantics.
- ctest — [CTest no-tests setting](https://cmake.org/cmake/help/latest/manual/ctest.1.html#cmdoption-ctest-no-tests), rolling manual. Mandatory execution guard.
- jaxrelease — [JAX changelog](https://docs.jax.dev/en/latest/changelog.html), 0.12.2 Dec21. Current pin; match jaxlib and plugins.
- jaxbench — [JAX benchmarking](https://docs.jax.dev/en/latest/benchmarking.html), rolling docs. Device sync and compile/transfer separation.
- jaxad — [JAX custom transforms](https://docs.jax.dev/en/latest/301/custom-jvp-vjp.html), rolling docs. Mode limitations and composability.
- jaxjet — [JAX Taylor Jet](https://docs.jax.dev/en/latest/jax.experimental.jet.html), rolling docs. Taylor derivative prior art.
- jaxrefs — [JAX Ref mutation](https://docs.jax.dev/en/latest/array_refs.html), rolling docs. Mutation under defined restrictions.
- jaxcallback — [JAX callbacks](https://docs.jax.dev/en/latest/external-callbacks.html), rolling docs. Effect/admissibility semantics.
- jaxcontrol — [JAX control flow](https://docs.jax.dev/en/latest/201/control-flow.html), rolling docs. scan/while scope and AD modes.
- jaxshape — [JAX shape polymorphism](https://docs.jax.dev/en/latest/export/shape_poly.html), rolling docs. Symbolic export distinct from concrete compilation.
- jaxpallas — [Pallas](https://docs.jax.dev/en/latest/pallas/index.html), rolling docs. Hardware-specific kernel models.
- jaxshard — [JAX parallelization](https://docs.jax.dev/en/latest/parallel.html), rolling docs. Sharding and collectives.
- stablehlo — [StableHLO spec](https://openxla.org/stablehlo/spec), rolling spec. Portable artifact scope.
- pjrt — [PJRT public interface](https://openxla.org/xla/pjrt/pjrt_integration), rolling docs. Device plugin integration.
- shardy — [Shardy compiler](https://openxla.org/shardy/dialect_agnostic_sharding), rolling docs. Sharding propagation.
- triton — [Triton](https://pypi.org/project/triton/), 3.9.0 Oct27. Published package version.
- mlir — [MLIR bufferization](https://mlir.llvm.org/docs/Bufferization/), rolling docs. Alias and buffer analysis, restrictions.
- torchrelease — [PyTorch release](https://pytorch.org/blog/pytorch-2-16-release-blog/), 2.16.0 Dec17. Feature announcements and competitor pin.
- torchfunc — [PyTorch function transform limitations](https://docs.pytorch.org/docs/2.16/func.ux_limitations.html), 2.16 docs. Mutation, side effects and transform scope.
- fsdp — [FSDP2](https://docs.pytorch.org/docs/2.16/distributed/fsdp.fully_shard.html), 2.16 docs. Sharding API and semantics.
- zero — [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/stable/zero3.html), 0.20.4 GA; rolling docs. Optimizer, gradients, parameters/offload.
- dcp — [Torch distributed checkpoint](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html), 2.16 docs. Reshard and async save/load.
- data — [Torch DataLoader](https://docs.pytorch.org/docs/2.16/utils/data.html), 2.16 docs. Data and workers.
- dlpack — [DLPack spec](https://github.com/dmlc/dlpack/blob/main/docs/source/python_spec.rst), rolling standard. Ownership and interop.
- arrow — [Arrow C data interface](https://arrow.apache.org/docs/format/CDataInterface.html), rolling spec. In-process data interchange.
- safetensors — [SafeTensors](https://huggingface.co/docs/safetensors/index), rolling docs. Tensor-only interchange.
- onnx — [PyTorch ONNX](https://docs.pytorch.org/docs/2.16/onnx.html), 2.16 docs. Export and opset scope.
- savedmodel — [TensorFlow SavedModel](https://www.tensorflow.org/guide/saved_model), rolling docs. Portable signatures.
- maxtext — [MaxText](https://github.com/AI-Hypercomputer/maxtext), public repo rolling. Actual training ecosystem, not Eshkol benchmark.
- mlperf — [MLPerf Training v6.1](https://mlcommons.org/2026/11/mlperf-training-v6-1-results/), 2026-11-16. Time-to-quality external benchmark methodology.
- vllm — [vLLM serving](https://github.com/vllm-project/vllm/releases/tag/v0.36.0), 0.36.0 Dec25. Serving reference release.
- sglang — [SGLang serving](https://github.com/sgl-project/sglang/releases/tag/v1.0.1), 1.0.1 Dec22. Serving reference release.
- sciml — [SciML benchmarks](https://docs.sciml.ai/SciMLBenchmarksOutput/stable/), rolling docs. Work/precision scientific benchmark.
- scimlsens — [SciML sensitivity](https://docs.sciml.ai/SciMLSensitivity/stable/), rolling docs. AD through solvers and nonlinear sensitivity.
- reactant — [Reactant](https://enzymead.github.io/Reactant.jl/stable/index), rolling docs. Julia MLIR/XLA and Enzyme AD alternative.
- semantics-prior — [Perturbation confusion](https://www.cambridge.org/core/journals/journal-of-functional-programming/article/perturbation-confusion-in-forward-automatic-differentiation-of-higherorder-functions/A808189A3875A2EDAC6E0D62CF2AD262), JFP 2019. First-class AD prior art and negative controls.
- retnet — [RetNet prior paper](https://arxiv.org/abs/2307.08621), arXiv 2307.08621v4. Recurrent and parallel retention prior art.
- ngpt — [nGPT paper](https://arxiv.org/abs/2410.01131), arXiv 2410.01131. Spherical representation prior art.
- qasm — [OpenQASM3](https://openqasm.com/versions/3.0/intro.html), 3.0. Circuit interface scope.
- aer — [Qiskit Aer](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html), rolling docs. Simulator scope.
- ray — [Ray Serve fault tolerance](https://docs.ray.io/en/latest/serve/production-guide/fault-tolerance.html), rolling docs. Managed distributed serving.
- rapids — [RAPIDS cuDF pandas](https://docs.rapids.ai/api/cudf/legacy/developer_guide/cudf_pandas/), legacy route docs. Fallback and interoperable dataset workflow.
- renv — [R renv](https://docs.posit.co/ide/user/ide/guide/environments/r/renv.html), rolling docs. Lock/restore environment.
- gradbench — [GradBench](https://github.com/gradbench/gradbench), rolling repo. Independent AD benchmark protocol.
- paip — [Norvig PAIP repo](https://github.com/norvig/paip-lisp), public repo. Pedagogical compatibility corpus, license details separate.

# Appendix D. Independent review and status

Independent public-source adversarial review: release metadata and artifact count, candidate counts, gate skip/no-tests behavior, current JAX/PyTorch pins and ADR0067 scope challenged and verified. Corrections incorporated: immutable Dec16 publication vs dated prepared record; separate successful publication producer from unrelated Homebrew and exact-SHA CI issues; 1,904/1,906 counts unresolved; define genuine executed device gates including CTest no-tests failure; treat MIR program as prospective, shared backend attribution vs optimized realistic comparison. Five separate research contributors examined public release, JAX/OpenXLA, PyTorch systems, AD/PL and wider ecosystem; root inspected the desktop roadmap and source read-only. The independent reviewer did not draft the report. Arithmetic fixtures run only in Python/NumPy toy/reference; not a native Eshkol or competitor benchmark. Independent substantive verdict: PASS after corrected 81-task ledger and narrative. Reviewer verified primary release/CI and competitor versions, claims and mathematical fixtures, reran both synthetic scripts byte-for-byte in the review environment, checked all 56 source keys and dependencies (81 unique tasks, 45 P0/26 P1/10 P2; P0 priority inherited by predecessors). Corrections include explicit release-publication fences .1→.2→.3→.4→.5→1.5; separate oracle definition from publication, claim-specific acceptance, corrected analytic directional-contraction description and actual counter, and minimized local evidence. No blocking mathematical or engineering findings remain in the scoped proposal. Implementation, actual accelerator/competitor benchmarking and formal compiler verification remain unperformed.

