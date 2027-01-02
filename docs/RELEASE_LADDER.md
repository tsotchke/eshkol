---
kind: project
status: current
owner-area: release
since: v1.3.6-evolve
sources:
  - ROADMAP.md
  - docs/COMPILER_ROADMAP.md
  - .icc/completion-oracles.yaml
---

# Release ladder: v1.3.6 through v2.0

> **Release update, 2027-01-01:** `v1.4.0-connection` **SHIPPED** on
> `2026-12-16` (`c0a9b9933`). `v1.4.1-connection` is **PREPARED FOR PUBLICATION**
> (`2026-12-23`, `tests/coverage/release_record.json`: OALR ABI v2 default,
> packaged Embedding SDK `Eshkol::ffi`, Executable MIR & zero-LLVM ISO C11 AOT
> per ADR-0067, `Eshkol-Core` HIR per ADR-0066, introspective CLI docs,
> 1,936/1,936 CTest, 520/520 VM parity, 1,840 declared constructs / 1,144
> builtins). Post-v1.4.1 work (v1.4.2+ non-finite geometry/topology/topos
> libraries and the v1.5.0 Open Mathematical Type System Programme) develops
> on dedicated feature branches without delaying v1.4.1 publication. The dated 2026-09-28 / 2026-10-19 planning snapshots below
> are retained verbatim for historical traceability.

> **Publication update, 2026-10-19:** [v1.3.6-evolve](https://github.com/tsotchke/eshkol/releases/tag/v1.3.6-evolve)
> was published at 11:53:31 UTC from source
> `341ac812ed600fd9d27c28e9509d66ab71363947`. The dated “prepared for
> publication” passages below retain their historical snapshot meaning.
> v1.4 development is active; its recovered integration scope and acceptance
> requirements are recorded in [the development plan](design/V1_4_CONNECTION_START_2026_10_19.md).


This is the single reconciled near-term release ladder for the roadmap and compiler roadmap. The publication order below includes every planned release. The gate-inventory statuses retain their dated repository evidence at `34fb71417df7273aba11889091a2c2542c8eedff` (master, 2026-09-28). A planned producer or oracle name is not evidence that its script, target, or receipt exists. The v1.3.5 source was released internally on 2026-09-22 and published on GitHub on 2026-09-27. The frozen release record keeps its internal release date. Owners are left unassigned where this snapshot records no named lane.

> **Status at v1.3.6-evolve (2026-10-09).** The v1.3.6 row's scope was admitted
> and the release is PREPARED FOR PUBLICATION per the release record; its
> contents, each with its pull request, are in the
> [ROADMAP v1.3.6 section](../ROADMAP.md#v136-evolve--runtime-fixes---prepared-for-publication).
> The gate-inventory rows for v1.4.0 through v1.5.0 retain the 2026-09-28 snapshot.

## Publication order and scope (2026-10-10)

The publication order is v1.3.6, v1.4.0, v1.4.1, v1.4.2, v1.4.3, v1.4.4, v1.4.5, then v1.5.0. There is no v1.3.7 release. Engineering can proceed concurrently, but publication requires each preceding release and the executable acceptance evidence for the current release. These scopes do not change the remaining acceptance requirements for v1.3.6.

| Release | Scope | Acceptance focus |
|---|---|---|
| **v1.3.6-evolve** | **SHIPPED 2026-10-19** (`341ac812e`). Published mathematics witnesses, certified intervals, checked allocation failures, exact browser numerics, and package contract. | The integrated source, all CI lanes, package and cross-platform qualification, and release readiness. |
| **v1.4.0-connection** | **SHIPPED 2026-12-16** (`c0a9b9933`). The connection, concurrency, linear-resource systems profile, arbitrary-depth AD (`ADR-0057`), exact-rational tensors (`ADR-0058`), WebGPU browser VM dispatch (`ADR-0029`), full Mathematics Programme, and PJRT CPU interface spike. | Bound producers and runtime evidence for the connection and language contracts. |
| **v1.4.1-connection** | **PREPARED FOR PUBLICATION 2026-12-23** (`tests/coverage/release_record.json`). OALR ABI v2 default (`ADR-0012` Stages 0–6), packaged Embedding SDK (`Eshkol::ffi` + cold-consumer gate), Executable MIR & zero-LLVM C11 AOT (`ADR-0067`), `Eshkol-Core` HIR (`ADR-0066`), 300k-hop VM portable tail transfer, and introspective CLI documentation. | Layout and persisted-format compatibility, packaged public artifacts, cold consumer tests, 1,936/1,936 CTest, and 520/520 VM parity. |
| **v1.4.2** | Parser, language, and runtime correctness (cyclic `equal?`, shadowed `owned`/`move`, first-class `values`/`call-with-values`), non-finite mathematics foundation (`P0–P1`, `P18–P21`), and Open Mathematical Type System `N01–N03` (`ADR-0068` evidence taxonomy + site protocol). | Direct JIT, AOT, VM, and WASM agreement, exact-vs-approx evidence enforcement, and independent `certcheck` / Lean 4 theorem replay. |
| **v1.4.3** | Exact numerics, parent descriptors, tagged ring carriers, `DictCall`, law evidence, carrier dispatch (`N04–N09`), and certified commutative algebra / non-finite topos core (`P2–P3`). | Exact-value and enclosure oracles, zero-LLVM carrier verification, and backend agreement. |
| **v1.4.4** | Shared VM/WASM semantic dictionary codec & cache (`N10–N11`), portable execution qualification, coherent cohomology & deep sites (`P4–P5`), and atomic checkpoint recovery. | Recorded platform, codec, and recovery tests on the integrated ABI and numeric contracts. |
| **v1.4.5-accelerate** | Device capability fallback (`N12`), full XLA/StableHLO production acceptance, and the accelerator device runtime (device gradients, sharding, bounded bf16, end-to-end training/inference). | Executed device-stage gates and end-to-end accelerator evidence. |
| **v1.5.0-intelligence** | Zero-LLVM HIR typeclasses, instances, associated types/FDs, tabled solver, qualified generalization/effects/FlowEnv (`N13–N17`), `define-ring-carrier` & external user-defined numeric carriers (`N18–N19`), `core.dbsp` GA, Noesis M2, and native-mesh bit-identity. | Dedicated `v1.5` release oracle, zero-LLVM HIR & Dual Adversarial GO gates, and native-mesh evidence. |
| **v2.0-starlight** | Open Mathematical Type System completion (`N20–N32`), Native Constructive Proof Kernel (`N32`), and Synthetic Differential Geometry & Cohesive Modal Types (`ADR-0069`, `N33`, Conformance Tests `T36–T40`). | Independent proof-kernel replay (`cohesive-sdg.v1`), crisp LEM isolation, and zero-abstraction DiLL/Taylor lowering. |

## Gate inventory and dated evidence

| Release | Scope and dependency | Owner lane | Producer / trace | Acceptance and blocker | Snapshot status |
|---|---|---|---|---|---|
| **v1.3.6-evolve** (planned as conditional) | Depends on the frozen v1.3.5-evolve tag `74dc40d68`. Narrow post-tag scope only. #727 is a draft for interval edge cases. The cold compiler-embedding consumer shows that the package does not ship the embedding header and static archive. State the published package documentation/contract here; do not claim the package already supports embedding or alias the compiler archive as the runtime. The current [FindEshkol package contract](../cmake/FindEshkol.cmake#L45) and [FFI API guide](api/eshkol_ffi.md#L3) are the source docs to update. #721 allocation work is admitted only after independent correctness and performance gates; #722 remains experimental. A complete embedding SDK is a separate v1.4.1 deliverable. | Unassigned | #727 draft; #721 follow-up after independent gates; #722 experimental. Cold compiler-embedding consumer probe; durable ICC receipt path pending. | Accept #727 only with a reproduced interval edge case and regression evidence; #721 must pass independently defined correctness and measured performance acceptance. v1.3.6 package work is the precise documentation/contract update the cold consumer probe calls for; full SDK acceptance requires the headers, LLVM/platform link contract, static archive and cold consumer tests. | **PREPARED FOR PUBLICATION** (status at 2026-10-09, release record `tests/coverage/release_record.json`): #727 (98f7db6db), #721 and #722 (experimental, doubly gated) were admitted, and the package contract is stated in `cmake/FindEshkol.cmake` and [the FFI guide](api/eshkol_ffi.md) (#729); the embedding SDK remains v1.4.1. Planning snapshot below. Conditional; source archive SHA-256 `0862dafe7dffba97202519a9b20fdc294cf97babccc54b018d58f5e3ae187968`, built from tag commit `74dc40d68`. Generated-program integration and 31-entry manifest pass; minimal embedding consumer requires `eshkol/eshkol_ffi.h` and `libeshkol-static.a`, which are not packaged. Planning snapshot `34fb71417df7273aba11889091a2c2542c8eedff`. |
| **v1.4.0-connection** | Depends on shipped v1.3.5; conditional v1.3.6 fixes are not prerequisites. Scope: networking, concurrency, resource-sound profile, linear types, ADR-0017 SBLC first slice, and limited W6 PJRT/XLA interface spike. | Core | `scripts/run_v14_connection_gate.sh`, `tests/coverage/release_record.json` (historical snapshot `34fb71417d` noted the v1.5 oracle still needed implementation). | Release acceptance requires ICC readiness, connection/resource deliverables, and SBLC first-slice criteria with bound producers/traces. | **SHIPPED 2026-12-16** (`c0a9b9933`; historical planning snapshot `34fb71417df7273aba11889091a2c2542c8eedff` superseded by tag). |
| **v1.4.1-connection** | Depends on shipped v1.4.0 and completes ADR-0012 Stages 3–6, `ESHKOL_MEMORY_ABI_V2=ON` default, VM 300k-hop portable tail transfer, packaged Embedding SDK (`Eshkol::ffi`), `Eshkol-Core` HIR (`ADR-0066`), Executable MIR / zero-LLVM C11 AOT (`ADR-0067`), and introspective CLI documentation. | Core | `abi_layout_pin_test`, `vm_portable_tail_transfer_vm`, `cold_embedding_sdk_install_test`, `scripts/run_v14_connection_gate.sh --v1.4.1-stage`. Package contract sources: [FindEshkol](../cmake/FindEshkol.cmake#L45) and [FFI guide](api/eshkol_ffi.md#L3). | Acceptance requires conversion of remaining inventory sites, persisted-format ABI declaration, final layout flip (`ESHKOL_MEMORY_ABI_V2=ON`), public header set, LLVM/platform link contract (`EshkolFfiLink.cmake`), packaged static archives, passing cold embedding consumers, 1,936/1,936 CTest, and 520/520 VM parity. | **PREPARED FOR PUBLICATION 2026-12-23** (`tests/coverage/release_record.json`): ADR-0012 Stages 0–6 complete, `ESHKOL_MEMORY_ABI_V2=ON` default with v1 rollback verified, WASM ABI v1+v2 geometry guard passing, VM 300k-hop tail transfer passing, and isolated installed-prefix cold SDK gate passing. |
| **v1.4.5-accelerate** | Publication must follow v1.4.1 and precede v1.5.0; engineering may run in parallel. Depends on v1.4.0 PJRT interface contract and v1.4.1 ABI contract work. Scope: device runtime on accelerator silicon: PJRT, StableHLO device execution, device gradients/geometric ops, region formation, multi-device sharding, bounded bf16, and end-to-end model training/inference. | Unassigned | `scripts/run_xla_gate.sh` exists for local qualification; hardware-backed `xla-tpu-ready` device receipts remain pending. | Each device stage needs an executable producer, trace, and acceptance result; final acceptance needs an end-to-end training and inference run on accelerator hardware. Publication is conditional on all device gates. If they are not ready, v1.5.0 slides; v1.4.5 does not move after it. | Planned, not shipped. Joint rebaseline applies across v1.4.5 and v1.5.0. |
| **v1.5.0-intelligence** | Depends on v1.4.5 publication and separately evidenced native mesh/data-parallel work. Scope: Open Mathematical Type System `N13–N19` (zero-LLVM HIR typeclasses, instances, associated types/FDs, tabled solver, qualified generalization/effects/FlowEnv, `define-ring-carrier`), `core.dbsp` GA, native PGO, Noesis M2, neuro-symbolic features, and W6 native mesh bit-identity. | Core | Dedicated `v1.5-intelligence` release oracle (replacing the earlier stub in `.icc/completion-oracles.yaml`) plus zero-LLVM HIR Dual Adversarial GO gates (`hir_typeclass_*_test`, `hir_verifier_test`). | Each claimed feature needs an executable gate. Release cannot proceed until v1.4.5 has published and the `v1.5-intelligence` oracle is bound to executable producers/traces. | Planned (in active development: `N13–N16` Dual-GO complete, `N17` in final hardening). |

## Developed branch candidates

The read-only portfolio audit covered 1,714 refs, 1,083 unique heads, and 169 worktrees against this master snapshot. Squash ancestry is not enough to prove content is new. Candidate paths were compared with master and findings below are admission leads, not accepted patches. Do not merge whole branches. The indexed [v1.4 branch portfolio](V14_BRANCH_PORTFOLIO.md) records all 19 focused candidates, exact heads, release lanes, classifications, evidence caveats, ICC alias status, and next gates. The [machine-readable portfolio](../.icc/v14-branch-portfolio.json) is the audit source. ICC aliases or tasks are missing or stale for several candidates. Register and bind each chosen candidate to its exact head before giving it release credit.

| Candidate and exact head | Current evidence/status | Next gate and ICC admission gap |
|---|---|---|
| GUW analytic oracle — `feat/v14-guw-analytic-oracle` @ `29065314225aeb26505838cc62e96a301b30324a` | 4 changed paths, 3 commits over master. Local JIT/AOT 2/2 receipt lacks head/source fingerprint, so it is not release evidence yet. | Bind the analytic `D^(3,3,2)` witness and permutation check to this exact source head, rerun the focused gate, then register/update `eshkol_v14_guw_oracle`. |
| Connection runtime — `feat/astra-v14-connection` @ `aaab5989dd6a1a3e1862b70587f9457f4695e843` | 27 paths, 25 differing from master. Bounded numeric IPv4/IPv6 TCP/UDP, synchronization, UTF-8/MessagePack fixes and loopback tests exist. No DNS/TLS/HTTP/WebSocket or compiler-enforced resource ownership; numeric handles need lifetime/cancellation/capability review. | Rebase/port only selected code to current master; resolve CMake, VM and LLVM conflicts; add evidence for resource lifetime/cancellation/capability behavior and missing promised protocols. No matching isolated ICC alias/task. |
| WebGPU residuals — `feat/astra-v14-webgpu` @ `2d0dc90774fbde968bbf5b33982c09566a63fbd9`; alternate VM lane `fix/webgpu-vm-master` @ `5292924738a88dc5bf4ee81ab37bb7db3f09be3c` | First branch is stacked on connection work and has 49 differing paths; VM lane has 23. A broad older train is substantially equal to master. No live browser compute receipt is established. | Compare residuals against current browser/WASM artifacts, select one focused lane, and capture live browser compute evidence on the integrated head. No dedicated candidate ICC alias/task. |
| XLA production — `feat/astra-xla-production` @ `2d8c73a63e52f6ed80f73b1ceeeed62b65bf445f` | 126 paths, 120 differing. PJRT/device lowering and S1–S9 harnesses exist on this head. S9 deliberately FAILS: device training restore, multi-device checkpoint reassembly, and atomic pair publication are incomplete; 2+ addressable PJRT devices are required for the multi-device gate. | Admit stages against the chosen exact current-master head, preserve FAIL on missing devices, complete S9 and resolve model-I/O/allocation dependencies before any v1.4.5 release claim. No current ICC candidate alias/task. |
| Math example stream — `math/g1-ipm-residual` @ `1bc5692996b3e7379f6d186564e1ada4ad68a4de` | 74 paths, 53 differing and 21 equal. Existing exact finite algebra/topology examples overlap shipped code; local IPM JIT/AOT 24/24 evidence lacks fingerprint; new Aoki examples lack equivalent traces. Finite computations are not general theorem proofs. Its ICC alias `eshkol-math-stream` is stale. | Reindex exact current source; classify examples individually, bind focused gates and traces, and keep runtime AD residuals separate. Do not copy its older `run_math_example_gate.sh` wholesale. |

Already shipped or superseded material receives no additional release credit. ADR-0012 Stages 0 to 2, the `core.dbsp` library, Noesis packaging and benchmark work, and the nested-carrier implementation are represented in master. The old full-carrier head `efed708b5bd5e570adbb132b75f31409ebe022a2` is substantially superseded. The ICC task inventory for this master snapshot returned zero tasks. Candidate registration and source-bound evidence remain an explicit blocker.

## Cross-document status corrections

ADR-0000's existing attainment table serves as the detailed architectural stage record. Its evidence supports **2 of 14 stages satisfied, 1 partial (Stage 5), and 11 not started**. The `0/14, 3 partial` and `0/14, 2 partial` summaries in `ROADMAP.md` and `docs/COMPILER_ROADMAP.md` were stale. This reconciliation records the current source snapshot and does not claim a fresh execution of the ADR gate scripts. The stage evidence remains in [`design/adr/0000-unified-trajectory.md`](design/adr/0000-unified-trajectory.md).

ADR-0012 records ABI migration Stages 0, 1, and 2 complete and Stages 3 to 6 proposed. Consequently v1.4.1 carries the remaining Stages 3 to 6. Describing Stages 1 to 6 as future work duplicates completed work. See [`design/adr/0012-object-abi-staged-migration.md`](design/adr/0012-object-abi-staged-migration.md).

The v1.3.5 release record remains bound to its frozen tag. This document
describes post-tag planning at the stated master snapshot and does not revise
the release record.
