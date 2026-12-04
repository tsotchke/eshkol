# Eshkol `v1.4.1-ABI` → `v1.5.0-intelligence` Master Blueprint: Compiler Simplification, Stage-by-Stage SOTA & Literature, and Standalone Public Noesis Architecture

> **Date:** 2026-12-03  
> **Scope:** Complete architectural simplification plan, primary literature & state-of-the-art review, ship-gating code-review checklists, and standalone public Noesis SDK contract across the full `v1.4.1-ABI` → `v1.4.2` → `v1.4.3` → `v1.4.4` → `v1.4.5-accelerate` → `v1.5.0-intelligence` trajectory (culminating in Differential Theorem Proving and Sequent Calculus across the compiler and language).  
> **Grounding:** Cross-sectioned with ICC call-graph community detection (`codebase_find_clusters`) and extraction plans (`codebase_extraction_plan`), exact Eshkol source file:line citations against `v1.4.0-connection` (`b5f346946`) and `v15/sequent-proof-theory-foundation` (`e5e694999`), and co-reviewed with **Tsotchke-chan** (`presence-2026-12-04-041659-7299`).

---

## Executive Architecture Overview

```mermaid
flowchart TD
    SRC["Eshkol Source (.esk) / R7RS Libraries"] --> PARSE["Explicit-Stack Parser & Sets-of-Scopes Expander (v1.4.2)"]
    PARSE --> TYPE["Bidirectional HoTT / Linear / Dependent Type Checker (5 TUs)"]
    TYPE --> SEQIR["Versioned Immutable EshkolIR / Sequent-Core IR (ADR-0066, v1.4.5 -> v1.5.0)"]
    SEQIR -->|"Single Source of Truth: Captures, Join-Point TCO, Layouts, Escape, Exactness"| LLVM["Modular LLVM Backend (12 TUs + 7 AD TUs)"]
    SEQIR -->|"eskb_writer.c (zero WASM bloat)"| VM["Modular C11 Bytecode VM (8 Native + 5 Compiler Sub-Files, <=1.93 MB WASM)"]
    SEQIR -->|"Pure Tensor Region Outlining"| XLA["StableHLO / PJRT / Shardy Accelerator Engine (v1.4.5-accelerate)"]
    SEQIR -->|"verify_sequent(ir_node, proof_tree) -> SHA256 Receipt"| PROOF["Zero-AI Proof Kernel (core.sequent + Cubical HoTT + certcheck)"]
    NOESIS["Standalone Public Noesis Repo (NoesisAPI.h + Aletheia + DBSP)"] -->|"Cold find_package(Eshkol) + eshkol.lock"| PROOF
    NOESIS -->|"Candidate Proofs / Neural Guidance (Never in TCB)"| PROOF
    NOESIS -->|"Differentiable AD / CHAD / SBLC"| XLA
```

### Headline Metrics & Architectural Invariants
1. **Monolith Footprint Reduction:** **115,964 LOC** across 6 monolithic compiler files decomposed into **~43 focused translation units (~800–2,500 LOC/TU)** with **zero public ABI breaks** — collapsing `llvm_codegen.cpp` ASan+UBSan peak RSS from **15.92 GiB (`-g`) / 3.93 GiB (`-g1`)** down to **<750 MiB/TU** (resolving `CMakeLists.txt:415-435` DD-17).
2. **Duplication Elimination:** **6 major analyses** currently implemented 2–3× across `parser.cpp`, `llvm_codegen.cpp`, `vm_compiler.c`, and `vm_native.c` collapse into a single immutable, versioned **`EshkolIR` / Sequent-Core IR (`ADR-0066`)** pass pipeline.
3. **Non-Negotiable Invariants:**
   - **100% 4-Engine Bit-Identical IEEE-754 Parity** across Native LLVM AOT, Native Bytecode VM, Browser WASM VM, and GPU/XLA (`-ffp-contract=off`, explicit ANF/sequent evaluation order).
   - **Browser WASM Budget `<= 1.93 MB`** (`scripts/lib/wasm_vm_sources.sh` stays pure C with zero C++ STL/LLVM linkage).
   - **Zero-AI Trusted Computing Base (TCB):** Every neural/differentiable proof candidate from Aletheia/Noesis is verified by the discrete `core.sequent` / Cubical HoTT kernel and sealed with a SHA-256 `VerificationReceipt`.

---

## Part 1: ICC-Guided Compiler Simplification & Monolith Decomposition

### 1.1 ICC Call-Graph Community Detection & Extraction Plan Summary

Running ICC's `codebase_find_clusters` and `codebase_extraction_plan` across the 6 compiler monoliths reveals strong natural modularity (`0.60–0.64`) hidden inside single translation units:

| Monolith File | Current LOC | ICC Modularity / Clusters | Primary Structural Bottleneck | Extraction / Coupling Finding |
|---|---:|---:|---|---|
| `lib/backend/llvm_codegen.cpp` | 48,067 | `0.611` / 14 clusters | `codegenCall` (`6,048L`, complexity `1,614`), `ControlFlowCallbacks::*Wrapper` (25+ manual setters, `124` outbound edges), 15.92 GiB ASan `-g` RSS | `generateIR`+`createBuiltinFunctions`+`createMainWrapper` (`2,369L`, cohesion `1.0`), `findFreeVariablesImpl` (`659L`, cohesion `1.0`), `differentiateOperation*` (`670L`, cohesion `1.0`). All 623 methods already declared in `inc/eshkol/backend/llvm_codegen.h` -> **zero ABI break** to split into 12 TUs. |
| `lib/backend/vm_native.c` | 23,297 | Flat switch (`0` intra-file edges) | `vm_dispatch_native` single `switch` (`12,146L`, `817` case arms) + `444` helpers (`L1-11151`) | `#include`d at `lib/backend/eshkol_vm.c:254`. Split into 8 `static` domain files behind a thin range router (`if (id < 300) ...`) preserving WASM unity build & LTO inlining. |
| `lib/backend/autodiff_codegen.cpp` | 15,600 | `0.600` / 6 clusters | `gradientJetPath` (`2,386L`), `emitRuntimeClosureGradient` (`1,192L`), `propagateGradient` (`1,234L`) | ICC extraction plan confirms extracting `propagateGradient`/`gradient`/`gradientHigherOrder`/`directionalDerivative`/`hessian`/`jacobian` (**6,276 LOC / 40% of file**) has **0 ABI edges** and only 4 exported methods. Split cleanly into 7 TUs using existing `inc/eshkol/backend/autodiff_codegen.h`. |
| `lib/frontend/parser.cpp` | 12,640 | `0.636` / 4 clusters | `parse_list` (`5,611–6,084L`, complexity `791`) | Public entry points live in `inc/eshkol/eshkol.h`. Add internal `lib/frontend/parser_internal.h` and split into 6 TUs (`<= 2,600L` each). |
| `lib/backend/vm_compiler.c` | 8,576 | 5 domain seams | `compile_expr_impl` (`2,290L`, `L6287-8576`) | `#include`d at `lib/backend/eshkol_vm.c:306`. Split into 5 domain sub-files (`scope`, `layouts_ext`, `modules`, `forms`, `expr`). |
| `lib/types/type_checker.cpp` | 7,784 | 5 domain seams | `synthesizeApplicationTask` (`1,377L`, `L1971-3348`) | All classes already declared in `inc/eshkol/types/type_checker.h` (`1,155L`). Split into 5–6 TUs with **zero public header changes**. |
| **Total** | **115,964** | — | **6 monoliths** | **~43 focused TUs (~800–2,500 LOC each), 0 public ABI breaks** |

---

### 1.2 Exact Zero-ABI-Break Decomposition Tables

#### A. `lib/backend/llvm_codegen.cpp` (48,067 LOC → 12–14 TUs)
*Public ABI header:* `inc/eshkol/llvm_backend.h` (465 LOC). *Internal class header:* `inc/eshkol/backend/llvm_codegen.h` (4,406 LOC — later split into `llvm_codegen_state.h` + domain declarations).

| Target Module (`lib/backend/`) | Exact Source Ranges & Key Symbols | Est. LOC |
|---|---|---:|
| `llvm_driver_link.cpp` | `L1–1979` (`eshkol_lld_on_path`, `append_host_*_link_args`, `coerceCallArgIntegerTypes`, `normalizeDebugLocations`, `applyOptimizerDiagnosticPolicy`) + `L48037–48067` (`eshkol_compile_llvm_ir_to_wasm_file`) | ~2,010 |
| `llvm_module_entry.cpp` | `L1980–4371` + `L5199–5617` (`generateIR`, `registerArenaFunctions`, `createDisplayTensorRecursiveFunction`, `createFunctionDeclaration`, `preGenerateTopLevelLambdas`, `declareNestedFunctions`, `createMainWrapper`) | ~2,800 |
| `llvm_exports_freestanding.cpp` | `L4372–5198` (`emitFreestandingScalarExportWrappers`, `emitSharedLibraryExportWrappers`, `verifyFreestandingKernelSafety`) | ~830 |
| `llvm_lowlevel_layout.cpp` | `L8260–9590` (`resolveLowLevelTypeInfo`, `resolveTargetIntrinsicCall`, `resolveUnsafeAsmCall`, `registerHardwareLayoutsAndStaticAsserts`, `registerHardwareLayout`, `evaluateConstLayoutExpr`, `evaluateStaticAssert`, `emitLayoutFieldAccess`, `resolveAtomic*Ordering`) | ~1,330 |
| `llvm_ast_dispatch.cpp` | `L5618–8259` (`codegenTypedASTTask`, `codegenClosureCall`, `codegenASTTask`) | ~2,400 |
| `llvm_closure_define.cpp` | `L9591–14249` (`codegenVariable`, `codegenOperationTask`, `codegenFunctionDefinition`, `codegenNestedFunctionDefinition`, `emitFfiPointerArgGuard`) | ~2,400 |
| `llvm_call_numeric_r7rs.cpp` | `L14250–15749` + `L17250–18249` (arith/order/exactness/math, complex, rational, parameters, bytevectors — replaces monolithic `codegenCallTask` `if`-chain with static dispatch table) | ~2,500 |
| `llvm_call_string_port_sys.cpp` | `L15750–17249` (strings, ports, `call-with-port`, R7RS environments, system/process/fs delegation) | ~1,500 |
| `llvm_call_tensor_dispatch.cpp` | `L18250–19249` + `L36181–37301` + `L42382–42880` (tensor/vector builtins, `codegenTensorVectorRef`, `codegenMatmul`, `codegenFFT`) | ~2,600 |
| `llvm_call_general.cpp` | `L19250–21254` (general call lowering, tail-call dispatch, variadic/closure call) | ~2,000 |
| `llvm_numeric_ops.cpp` | `L21255–24047` + `L27475–27726` (`emitMachineIntegerOp`, `hottOptimizedBinaryArith`, `codegenMathFunctionOnTagged`, `codegenModulo`, `codegenNumericPredicate`) | ~2,800 |
| `llvm_control_runtime.cpp` | `L24048–28999` excl. numeric preds (`codegenGuard`, `codegenCallCC`, `codegenWithExceptionHandler`, `codegenQuasiquote`, `compilePatternMatch`, `codegenMatch`, `codegenDo`, `codegenExtern`, `codegenSchemeReportEnvironment`) | ~2,400 |
| `llvm_tco_analysis.cpp` + `llvm_escape_freevar.cpp` | `L29000–34061` (`splitFunctionForTailDriver`, `guardClauseExprCannotRaise`, `collectLoopBoundNames`, `loopNeedsGuardReplay`, `isInTailPosition`, `findTailCalls`, `collectMutualTailCallSites`, `computeParallelWorkerReachability`, `iterScopeSafeExpr`, `emitTCOBackEdge`, `astScanVar`, `findFreeVariablesImpl`) — **retired in `v1.4.5/v1.5.0` by `ADR-0066` IR** | ~2,500 × 2 |
| `llvm_lambda_let.cpp` | `L34062–36180` (`codegenLambda`, `codegenNamedLet`) | ~2,100 |
| `llvm_symbolic_quote_misc.cpp` | `L37302–45972` excl. FFT (`simplifySymbolicAST`, `differentiateOperationSymbolic`, `tryEncodeQuotedDatum`, `codegenQuotedOperation`, `codegenWithRegion`, `codegenCompoundCarCdr`, `resolveLambdaFunction`, `lookupInlineBuiltin`) | ~2,500 |
| `llvm_callbacks_glue.cpp` | `L45973–48036` (`ControlFlowCodegen` / `BindingCodegen` / `CollectionCodegen` ~90 callback trampolines — collapse `ControlFlowCallbacks` 25+ manual setters into a clean virtual interface or direct reference once split) | ~2,060 |

#### B. `lib/backend/vm_native.c` (23,297 LOC → 8 Included Domain Files)
| Target Sub-Module (`lib/backend/`) | Helpers + `vm_dispatch_native` Case Ranges | Est. LOC |
|---|---|---:|
| `vm_native_math_numeric.c` | Helpers `L8131–8999`, `L10006–10649` + cases `L11152–12999` (IDs `20–260`, `300–319`, `2100–2118` `i128`) + `L19000–19999` | ~2,500 |
| `vm_native_tensor_ml.c` | Helpers `L5013–6136` + cases `L13000–14999` (IDs `410–480`, `800–803`) + `L20000–20300`, `L22000` (`1830`) | ~2,500 |
| `vm_native_autodiff.c` | Helpers `L7021–7847` (`vm_ad_field_*`, `vm_ad_level_*`, `vm_gradient_compute`) + cases IDs `370–409` (`L18553+`) | ~1,800 |
| `vm_native_io_reader.c` | Helpers `L9020–9999` (`vm_string_to_number_value`, `vm_reader_*`) + cases `L15000–15999` (IDs `586–619`) | ~2,000 |
| `vm_native_web_net.c` | Helpers `L1006–1999`, `L3039–3999` + cases `L16000–17999` (IDs `1995–2073` LRU, EventEmitter, WebSocket, Tree-sitter) | ~2,500 |
| `vm_native_fs_process.c` | Helpers `L4055–5012`, `L11034` (`sqlite`) + cases `L21000–22999` (IDs `1749–1829` fs, locks, `process-spawn*`, `io-poll`) | ~2,300 |
| `vm_native_collections_text.c` | Helpers `L2008–3038`, `L7848–8130` + cases `L18000–18999` (IDs `663–699`), `L20300–20999` (IDs `900+`), `L19000–19300` | ~2,200 |
| `vm_native_lowlevel_host.c` | Helpers `L39–1005` (`eshkol_region_handle_*`), `L6137–7020` (`eshkol_vm_install_host_natives`) + cases `L23000–23297` (IDs `2916–2934`), `L14500–14999` (IDs `500+`) | ~2,000 |

#### C. `lib/backend/autodiff_codegen.cpp` (15,600 LOC → 7 TUs)
| Target Module (`lib/backend/`) | Exact Source Ranges & Key Symbols | Est. LOC |
|---|---|---:|
| `autodiff_forward_jet.cpp` | `L1–2290` (`adPertLevelLoad`, `towerCtxPop`, `seedForwardAndPush*`, `popAndExtractForwardCorePlain`, `dualAdd..dualLog2`) + `L15340–15600` (ML activations) | ~2,550 |
| `autodiff_tape_record.cpp` | `L2291–3535` (`recordADNodeBinary/Unary/Tensor/Custom`, `createADVariable`) + `L14869–15339` (nested tape ctx) | ~1,720 |
| `autodiff_ast_eligibility.cpp` | `L3972–4478`, `L10465–10740`, `L13181–13471` (tensor/cons/escape/exact-tower eligibility & capture loading) | ~1,070 |
| `autodiff_gradient.cpp` | `L3536–3971` + `L4479–6590` (`derivativeHigherOrder`, `gradientHigherOrder`, forward-jet gradient) | ~2,400 |
| `autodiff_jacobian_closure.cpp` | `L4852–6044` (`emitRuntimeClosureGradient`), `L6591–9638` (reverse-vector gradient + `jacobian`) | ~2,300 |
| `autodiff_taylor_tower.cpp` | `L9639–10464` + `L10741–11081` (`derivative`, `tryMonomorphizedTaylor`, `tryExactTowerRoute`, ESH-0186/0187 recurrences) | ~1,170 |
| `autodiff_vector_calc.cpp` + `autodiff_reverse_backprop.cpp` | `L11082–13180` (`hessian`, `divergence`, `curl`, `laplacian`, `directionalDerivative`) and `L13472–14868` (`backpropagate`, `propagateGradient`) | ~2,100 + ~1,400 |

#### D. `lib/frontend/parser.cpp` (12,640 LOC → 6 TUs), `lib/backend/vm_compiler.c` (8,576 LOC → 5 Sub-Files), `lib/types/type_checker.cpp` (7,784 LOC → 6 TUs)
- **`parser.cpp` → 6 TUs** (via internal `lib/frontend/parser_internal.h`): `parser_lexer_atoms.cpp` (`L1–2737`, `L11741–12640`), `parser_types_patterns.cpp` (`L2738–3282`, `L4366–4733`), `parser_quotes_desugar.cpp` (`L3283–4365`), `parser_modules_r7rs.cpp` (`L4734–5656`, `L8163–9502`), `parser_core_forms.cpp` (`L5657–8162`), `parser_math_autodiff_ffi.cpp` (`L9503–11740`).
- **`vm_compiler.c` → 5 sub-files** (`#include`d in `eshkol_vm.c`): `vm_compiler_scope.c` (`L1–1059`), `vm_compiler_layouts_ext.c` (`L1060–1742`), `vm_compiler_modules.c` (`L1916–3848`), `vm_compiler_forms.c` (`L1743–1915`, `L3849–6286`), `vm_compiler_expr.c` (`L6287–8576`).
- **`type_checker.cpp` → 6 TUs**: `type_context_borrow.cpp` (`L1–908`), `type_synth_core.cpp` (`L909–3909`) + `type_builtin_sigs.cpp` (`~1,000L`), `type_narrowing_control.cpp` (`L3910–5384`), `type_linear_dims.cpp` (`L5385–6745`), `type_bidirectional_dependent.cpp` (`L6746–7784`).

---

### 1.3 Six Duplicated Analyses Eliminated by `ADR-0066` Sequent-Core / `EshkolIR`

Tsotchke-chan (`presence-2026-12-04-041659-7299`) identified extracting a **lightweight, immutable, versioned `EshkolIR` / Sequent-Core layer** between parsing and execution as the **single highest-leverage LOC and coupling reducer** in the entire codebase — simultaneously enabling standalone Noesis to consume `EshkolIR` without linking the full parser or VM. Cross-sectioned with ICC and exact source lines, it eliminates **6 duplicated compiler passes**:

| # | Duplicated Analysis | Current Duplicated Locations | Unified `ADR-0066` Sequent-Core / `EshkolIR` Representation |
|---:|---|---|---|
| 1 | **Closure Capture & Mutable-Capture Boxing** (3×) | `parser.cpp:3814-3981, 4306-4545`; `llvm_codegen.cpp:13188, 32419-34053`; `vm_compiler.c:4827-4874, 5097, 5805, 6487-6515` | Explicit `Closure(captures[], boxed_mask, body)` + `CellAlloc`/`CellLoad`/`CellStore` nodes computed once. |
| 2 | **TCO / Join-Point & `guard`-Replay Lowering** (2×) | `llvm_codegen.cpp:29004-32386`; `vm_compiler.c:245-310, 4278-4518, 7821-7989` (`inc/eshkol/backend/join_point_analysis.h` already landed on `v1.5`) | First-class **Join Points** (`JoinBind j(params) = body` / `Jump j(args)`). LLVM lowers to SSA `phi`+`br`; VM lowers to `OP_TAIL_CALL` / local-slot store + `OP_JMP`. |
| 3 | **Internal-Define → `letrec*` & Forward-Slot Predecl** (3×) | `parser.cpp:4031-4305`; `llvm_codegen.cpp:3718, 4262, 13202-13604`; `vm_compiler.c:380, 589, 638, 4875-5048` | Canonical `LetRec` / `RecGroup` SCC lowering with explicit initialization order before backend codegen. |
| 4 | **Hardware Layouts, `static-assert`, `sizeof`/`offsetof`** (2× verbatim) | `llvm_codegen.cpp:8821-9466`; `vm_compiler.c:1060-1615` | Resolved once into constant integer literals + typed byte-offset load/store ops. |
| 5 | **Escape, Iteration-Nursery & Continuation Locality** (LLVM-only → VM parity) | `llvm_codegen.cpp:24658, 31152-31835, 32883-32892`; `vm_compiler.c:6137`; `vm_native.c:148-220` | `RegionScope` / `EscapeClass { Stack, IterNursery, Heap }` + `ContLocality { OneShotLocal, Escaping }` metadata on IR binders. |
| 6 | **Exactness / Numeric Tower & R7RS Sugar** (2–3×) | `parser.cpp:8194-9502`; `vm_compiler.c:1992-2045, 3903-4070`; `llvm_codegen.cpp:14250-15749, 22092-22679, 27475-27726`; `vm_native.c:8131-8999, 10210-12999` | Desugar R7RS forms once before IR; represent numeric ops with explicit `ExactnessMode` + `NumericOp` (non-FMA IEEE-754). |

#### Preserving 100% 4-Engine IEEE-754 Parity & 1.93 MB WASM Budget
- **IEEE-754 Bit-Identity:** `EshkolIR` / Sequent-Core forbids FMA contraction (`-ffp-contract=off`, `CMakeLists.txt:50-64`), fixes evaluation order via ANF/sequent `Let` bindings, and emits canonical rounding/NaN/exactness coercions.
- **1.93 MB WASM Budget:** `scripts/lib/wasm_vm_sources.sh` (`vm_wasm_repl.c` + `eshkol_vm.c`, `-DESHKOL_VM_WASM -DESHKOL_VM_NO_DISASM`) stays **pure C with zero C++ STL/LLVM linkage**. Host C++ Sequent-Core emits `.eskb` bytecode via `eskb_writer.c` (0 WASM bytes added); browser REPL retains the compact `vm_compiler.c` unless an exception/RTTI-free `-Os` frontend proves a net size reduction under a hard CI `<= 1.93 MB` gate.

#### Phased Compiler Refactoring Schedule
1. **`v1.4.1-ABI` (Mechanical TU Splits, Zero Semantic Change):** Split `llvm_codegen.cpp` → 12–14 TUs, `autodiff_codegen.cpp` → 7 TUs, `type_checker.cpp` → 6 TUs. **Gate:** Peak ASan+UBSan RSS `< 1.0 GiB/TU` (down from 15.92 GiB `-g` / 3.93 GiB `-g1`), 100% identical exported symbols, full `ctest`.
2. **`v1.4.2` (Frontend & VM Decomposition, Zero Semantic Change):** Split `parser.cpp` → 6 TUs, `vm_native.c` → 8 domain files, `vm_compiler.c` → 5 sub-files. **Gate:** 4-engine bit-identical parity + WASM `.wasm` size delta `<= +0 KB`.
3. **`v1.4.5-accelerate` (Stand up `lib/ir/sequent_core/` / `EshkolIR`):** Introduce `ir_nodes.cpp`, `ast_to_sequent.cpp`, `capture_boxing_pass.cpp`, `join_point_tco_pass.cpp`, `escape_region_pass.cpp`, `layout_const_pass.cpp`, `ir_verifier.cpp`, `sequent_to_eskb.cpp`. **Gate:** Dual-mode differential test (`--ir=legacy` vs `--ir=sequent-core`) 100% bit-identical across all 4 engines.
4. **`v1.5.0-intelligence` (Retire Legacy Paths & Lock Single Source of Truth):** Delete `--ir=legacy` and duplicated AST walkers in `parser.cpp`/LLVM/VM; shrink `inc/eshkol/backend/llvm_codegen.h`; enforce CI lint cap `<= 2,500 LOC/TU` and WASM `<= 1.93 MB`.

---

## Part 2: Stage-by-Stage SOTA, Primary Literature & Ship-Gating Code Review (Cross-Sectioned with Eshkol Code)

### Stage 1: `v1.4.1-ABI` — Tagged-Value / Object ABI v2 (`ADR-0012` Stages 3–6) & Cold Embedding SDK
*Eshkol cross-section:* `inc/eshkol/eshkol.h`, `inc/eshkol/abi_fingerprint.h`, `inc/eshkol/eshkol_ffi.h`, `docs/design/adr/0012-object-abi-staged-migration.md`, `lib/backend/vm_arena.c` (`VmObjectHeader` reconciliation where `VM_SUBTYPE_STRING=2` vs `HEAP_SUBTYPE_STRING=1`), `CMakeLists.txt:3839-3940`, `cmake/FindEshkol.cmake`.

- **Canonical Primary Literature:**
  - Gudeman, D. (1993). *Representing Type Information in Dynamically Typed Languages*. Univ. of Arizona TR 93-27.
  - Ierusalimschy, R., de Figueiredo, L. H., & Celes, W. (2005). *The Implementation of Lua 5.0*. J.UCS 11(7), 1159–1176. (16-byte tagged-union `TValue` + C-API stack discipline).
  - Ullrich, S., & de Moura, L. (2019). *Counting Immutable Beans: Reference Counting Optimized for Purely Functional Programming*. IFL 2019. (Lean 4 `lean.h` ABI, 8-byte pre-payload header, owned vs. borrowed FFI conventions).
  - Tofte, M., & Talpin, J.-P. (1997). *Region-Based Memory Management*. Information & Computation 132(2), 109–176. (Formal foundation for Eshkol OALR arena lifetimes).
  - Bezanson, J. et al. (2017). *Julia: A Fresh Approach to Numerical Computing*. SIAM Review 59(1), 65–98; Sivaramakrishnan, K. C. et al. (2021). *Retrofitting Effect Handlers onto OCaml*. PLDI 2021, 206–221.
  - Platform ABIs: *System V AMD64 ABI*, *ARM AAPCS64*, *Microsoft x64/ARM64 Calling Conventions*.
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** PUC-Lua's opaque context handles + `abi_version`/`struct_size` handshake; Lean 4's explicit borrowed vs. owned C header annotations + `static_assert` layout locks; GNU Guile's `scm_c_with_continuation_barrier` at `extern "C"` boundaries; OCaml 5's explicit blocking-section release for host I/O & GPU waits.
  - **Avoid:** LuaJIT's 47-bit NaN-boxing in the public C ABI (breaks LA57/ARM64 TBI/MTE and exact `int64`/dual payloads); `setjmp`/`longjmp` across C++ host frames; Julia-style process-global singleton state or manual `JL_GC_PUSH`/`POP` stack rooting; OCaml's 63-bit tagged integers.
- **Ship-Gating Code-Review Checklist:**
  1. **Windows x64 16-Byte Struct Pass-by-Value Divergence:** `eshkol_tagged_value_t` (16B) passes in 2 regs on SysV/AAPCS64 but via hidden stack pointer on Win64 — prefer `const eshkol_tagged_value_t*` / out-params in public `eshkol_ffi.h`.
  2. **Negative-Offset Header Alignment & Strict Aliasing:** Verify `ESHKOL_GET_HEADER(ptr)` (`-8` bytes) always sits on ≥16B-aligned payloads and compiles cleanly under `-fstrict-aliasing`.
  3. **OALR Arena Escape Across C FFI:** Enforce explicit arena/handle lifetime tokens on any heap-backed value returned to host C/C++.
  4. **Continuation & C++ Exception Barriers:** Install hard continuation barriers (`call/cc`/`dynamic-wind`) and catch-all C++ → `eshkol_status_t` guards at every `extern "C"` entry point.
  5. **Padding-Byte Determinism & Persisted Format Versioning (Stage 5):** Zero all padding/reserved bytes in `eshkol_tagged_value_t`/`eshkol_object_header_t`; stamp ABI version headers in `.eskb`, KB, and `.qlmw` files before flipping `ESHKOL_MEMORY_ABI_V2=ON` (Stage 6).

---

### Stage 2: `v1.4.2` — Explicit-Stack Parser, Sets-of-Scopes Hygiene, R7RS Libraries & `ADR-0060`
*Eshkol cross-section:* `lib/frontend/parser.cpp` (6 TUs), `lib/frontend/macro_expander.cpp`, `lib/backend/vm_compiler.c` (`vm_compiler_modules.c`), `docs/design/adr/0060-program-entry-and-physical-names.md`, `lib/core/sequent.esk` (backport/expose from `v15/sequent-proof-theory-foundation`), `lib/core/ad.esk`.

- **Canonical Primary Literature:**
  - Flatt, M. (2016). *Binding as Sets of Scopes: Notes on a New Model of Macro Expansion for Racket*. POPL 2016, 705–717.
  - Kohlbecker, E., Friedman, D. P., Felleisen, M., & Duba, B. (1986). *Hygienic Macro Expansion*. LFP 1986, 151–161; Dybvig, R. K., Hieb, R., & Bruggeman, C. (1993). *Syntactic Abstraction in Scheme*. LSC 5(4), 295–326; Flatt, M. (2002). *Composable and Compilable Macros: You Want it When?* ICFP 2002, 72–83.
  - Shinn, A., Cowan, J., & Gleckler, A. A. (2013). *R7RS-small* (§4.3 Macros, §5.4 Syntax definitions, §5.6 Libraries).
  - Pratt, V. R. (1973). *Top Down Operator Precedence*. POPL 1973, 41–51; Aho, Lam, Sethi, & Ullman (2006). *Compilers* (2nd ed.).
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** Racket's `Syntax = Datum + ScopeSet + SourceLoc` with use-site scopes; Clang's `BalancedDelimiterTracker` + hard depth budgets; Rust's macro call-site + definition-site span diagnostics & expansion fuel caps; Chez/Chibi strict R7RS §5.6 library DAGs & `only`/`except`/`prefix`/`rename`.
  - **Avoid:** Racket's arbitrary multi-phase tower (`for-meta k`) before R7RS phase-0/1 is airtight; V8-style dual parsers (`PreParser` vs `Parser` drift); OS stack-probe heuristics instead of explicit heap worklists.
- **Ship-Gating Code-Review Checklist:**
  1. **Use-Site Scopes in Internal Definition Contexts:** Verify Flatt's POPL 2016 capture/ambiguity torture suite for macros expanding to `(define ...)` inside `let`/`lambda`.
  2. **Scope-Set Ambiguity Diagnosis:** Incomparable maximal scope subsets must raise an *ambiguous binding* error, never pick hash-table order.
  3. **End-to-End Bounded Compilation:** Verify explicit heap worklists + fuel/depth budgets in parser, macro expander, alpha-conversion, and codegen (test 100k-deep fuzzed S-expressions).
  4. **R7RS Library Identity & Immutability:** `(import (rename ...))` must preserve `free-identifier=?` in exported macros (`=>`, `else`, `_`, `...`), reject circular imports, and forbid `set!` on imported bindings.
  5. **ADR-0060 Symbol Isolation & Entry Parity:** Injective `_ESK...` physical names for all user/stdlib symbols; unified `main` across AOT/JIT/VM; `eshkol-run -r script.esk -- args...`.

---

### Stage 3: `v1.4.3` — Certified Numerics: Ball Arithmetic, Taylor Models, GUW & EFT/Ozaki-II
*Eshkol cross-section:* `lib/core/ad/rigorous_interval.esk`, `lib/core/ad/taylor_models.esk`, `lib/core/ad/interval_jet.esk`, `lib/core/ad/sparse_guw.esk`, `lib/core/runtime_taylor.c`, `lib/backend/autodiff_taylor_tower.cpp`, `lib/backend/llvm_numeric_ops.cpp`, `CMakeLists.txt:50-64` (`-ffp-contract=off`).

- **Canonical Primary Literature:**
  - Fousse, L. et al. (2007). *MPFR: A Multiple-Precision Binary Floating-Point Library with Correct Rounding*. ACM TOMS 33(2), Art. 13.
  - Johansson, F. (2017). *Arb: Efficient Arbitrary-Precision Midpoint-Radius Interval Arithmetic*. IEEE Trans. Computers 66(8), 1281–1292.
  - Makino, K., & Berz, M. (2003). *Taylor Models and Other Validated Functional Inclusion Methods*. IJPAM 4(4), 379–456; Berz & Hoffstätter (1998), *Reliable Computing* 4(1), 83–97.
  - Griewank, A., Utke, J., & Walther, A. (2000). *Evaluating Higher Derivative Tensors by Forward Propagation of Univariate Taylor Series*. Math. Comp. 69(231), 1117–1130; Griewank & Walther (2008), *Evaluating Derivatives* (2nd ed., Ch. 13).
  - Ogita, T., Rump, S. M., & Oishi, S. (2005). *Accurate Sum and Dot Product*. SIAM J. Sci. Comput. 26(6), 1955–1988; Ozaki et al. (2012), *Numerical Algorithms* 59(1), 95–118 (Ozaki-I); Ozaki, Uchino, & Imamura (2025), *Ozaki Scheme II* (arXiv:2504.08009).
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** FLINT 3/Arb midpoint-radius ball arithmetic (avoids endpoint cancellation); COSY/Flow*/`TaylorModels.jl` sweep-to-remainder invariants; GUW univariate Taylor ray interpolation ($O(\binom{n+d-1}{d})$ vs $O(n^d)$); `TwoSum`/`TwoProd` EFTs and Ozaki-II RNS/CRT modular GEMM with Cauchy–Schwarz scaling.
  - **Avoid:** Fast-math (`-ffast-math`, `reassoc`, `contract`) anywhere near EFT/ball/Taylor code (destroys `(a+b)-a` error terms); bare `fesetround()` across LLVM optimization passes without `llvm.experimental.constrained.*`; naive nested forward-over-forward duals for order $k \ge 3$ (perturbation confusion, Siskind & Pearlmutter 2008).
- **Ship-Gating Code-Review Checklist:**
  1. **Zero Fast-Math Flags & Constrained Directed Rounding:** Audit LLVM IR of all EFT/ball/Taylor kernels for zero `fast`/`reassoc`/`contract`/`nsz`/`arcp` flags.
  2. **Taylor-Model Sweep-to-Remainder Invariant:** Verify domain checks ($0 \notin \text{range}$ for `1/x`, `log`), truncation remainder $>k$, AND per-coefficient FP roundoff all swept into $I_R$.
  3. **Subnormal Underflow/Overflow in Outward Rounding:** Handle `|x| < DBL_MIN`, `±0.0`, `±Inf`, `NaN` with `DBL_TRUE_MIN` / `nextafter` / exact `mag_t`.
  4. **GUW Combinatorial Weight Conditioning:** Use exact rational/bignum or ball weights for alternating signs $\gamma_{\mathbf{i}}$ at order $d \ge 4$.
  5. **Ozaki-II CRT Modulus Bound:** Prove $M = \prod m_i > 2 \max |C_{ij}|$ or fail-closed / fall back to adaptive splitting.

---

### Stage 4: `v1.4.4` — Differential Fuzzing, Crash-Safe Checkpoints, Reproducible Builds, Packaging/LSP & WebGPU
*Eshkol cross-section:* `tools/pkg/eshkol_pkg.cpp`, `tools/lsp/eshkol_lsp.cpp`, `exe/eshkol.cpp`, `lib/frontend/workspace.cpp`, `lib/backend/gpu/`, `scripts/lib/wasm_vm_sources.sh`, `CMakeLists.txt` reproducible build flags.

- **Canonical Primary Literature:**
  - Yang et al. (2011). *Finding and Understanding Bugs in C Compilers (Csmith)*. PLDI 2011; Livinskii, Babokin, & Regehr (2020). *YARPGen*. OOPSLA 2020; Torlak & Bodik (2014). *Rosette*. PLDI 2014; Regehr et al. (2012). *C-Reduce*. PLDI 2012.
  - Pillai et al. (2014). *All File Systems Are Not Created Equal*. OSDI 2014; Rebello et al. (2020). *Can Applications Recover from fsync Failures?* USENIX ATC 2020; Mohan et al. (1992). *ARIES*. ACM TODS 17(1).
  - Lamb, C., & Zacchiroli, S. (2022). *Reproducible Builds*. IEEE Software 39(2), 62–70.
  - W3C *WebGPU & WGSL Specifications* (Uniformity Analysis & Memory Model, 2024/2025); WebAssembly CG *JavaScript Promise Integration (JSPI)* (2024).
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** 4-backend differential oracle (VM vs. LLVM `-O0` vs. LLVM `-O3` vs. REPL JIT) with automated delta-reduction; SQLite/LMDB `write(tmp) → fsync(tmp) → rename → fsync(dir)` + monotonic generation counter + BLAKE3/CRC32C checksum; `SOURCE_DATE_EPOCH` + `-ffile-prefix-map` + deterministic container iteration; Dawn/wgpu WGSL uniformity + Wasm JSPI (no Asyncify 2× code bloat).
  - **Avoid:** `rename()` without `fsync(tmp)` and `fsync(parent_dir)` (or `F_FULLFSYNC` on macOS); `std::unordered_map` / pointer-keyed iteration in IR/symbol emission; assuming native `f64` in WebGPU WGSL core.
- **Ship-Gating Code-Review Checklist:**
  1. **Exact Crash-Atomic Syscall Sequence & Fault Injection:** Test `ENOSPC`/`EIO` mid-write; verify prior committed checkpoint stays intact.
  2. **Deterministic Compiler Output (`diffoscope` Gate):** Audit symbol tables, capture vectors, and module export lists for pointer-order nondeterminism.
  3. **Rich Differential Fuzz Coverage:** Exercise mutable closures, `call/cc`, OALR regions, nested AD tapes, and bignum promotion — checking stdout, stderr, and exit codes.
  4. **WGSL Uniformity & Barrier Audit:** Zero `workgroupBarrier()` inside thread-divergent branches; explicit `storageBarrier()` between write/read phases; explicit bounds checks (WGSL silently clamps OOB).
  5. **JSPI Suspension Safety:** No live C/Eshkol pointer into volatile JS/Wasm heap views across `mapAsync` suspension.

---

### Stage 5: `v1.4.5-accelerate` — StableHLO/PJRT Outlining, GSPMD/Shardy Auto-Sharding, Bounded BF16 & S9 Multi-Device Checkpoints
*Eshkol cross-section:* `lib/backend/xla/`, `lib/backend/llvm_call_tensor_dispatch.cpp`, `lib/backend/autodiff_reverse_backprop.cpp`, `lib/ml/autograd.esk`, `docs/RELEASE_LADDER.md` (must publish before `v1.5.0-intelligence`).

- **Canonical Primary Literature:**
  - Lattner et al. (2021). *MLIR: Scaling Compiler Infrastructure for Domain Specific Computation*. CGO 2021, 2–14.
  - Frostig, Johnson, & Leary (2018). *Compiling Machine Learning Programs via High-Level Tracing (JAX/XLA)*. SysML 2018; OpenXLA *StableHLO Specification* & *PJRT C API* (2023–2025).
  - Xu et al. (2021). *GSPMD: General and Scalable Parallelization for ML Computation Graphs*. arXiv:2105.04663; OpenXLA / DeepMind (2024). *Shardy (`sdy` MLIR Dialect)*; Zheng et al. (2022). *Alpa*. OSDI 2022, 559–578.
  - Higham (2002). *Accuracy and Stability of Numerical Algorithms* (2nd ed.); Connolly, Higham, & Mary (2021). *Stochastic Rounding and its Probabilistic Backward Error Analysis*. SIAM J. Sci. Comput. 43(1); Zamirai et al. (2020). *Revisiting BFloat16 Training*. arXiv:2010.06192.
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** StableHLO as portable accelerator IR strictly behind the dynamic `PJRT_Api` C plugin boundary (zero coupling to unstable XLA C++ headers); Shardy (`sdy`) axis-based sharding annotations + explicit collective cost reports; JAX/Dynamo-style graph-break diagnostics + shape-polymorphic cache keys; Orbax/PyTorch-DCP topology-independent sharded checkpoints ($N \to M$ device resharding).
  - **Avoid:** Opaque auto-sharding inserting hidden $O(N)$ `all-gather`s inside inner loops; silent per-step recompilation storms; rank-0 host-RAM gathering during checkpoint writes.
- **Ship-Gating Code-Review Checklist:**
  1. **Purity & Non-Aliasing Proof Before Outlining:** Prove zero mutable closure captures, OALR aliasing, or host I/O inside StableHLO regions.
  2. **Deterministic SPMD Collective Ordering:** Every rank must issue collectives (`all-reduce`/`all-gather`) in identical order with identical shapes/dtypes.
  3. **BF16 Swamping & Stateless Counter PRNG:** Enforce Kahan or FP32 master accumulation for bf16 updates; stochastic rounding must use Philox/Threefry keyed by `(step, device_id, tensor_offset)`.
  4. **Async PJRT Buffer Lifetime vs. OALR Arena:** Never free/reuse a host staging buffer before `PJRT_Event` completion.
  5. **S9 Multi-Device Checkpoint Integrity:** Atomic per-shard checksummed write + coordinator atomic manifest commit after barrier-ack; verify $N \to M$ ($N \neq M$) resharding round-trip bit-equality.

---

### Stage 6: `v1.5.0-intelligence` — Differential Theorem Proving, Focused Sequent Calculus, DBSP GA & Native PGO/WPO
*Eshkol cross-section:* `docs/design/adr/0066-sequent-proof-theory-and-join-points.md`, `lib/core/sequent.esk` (`40985c253`), `tests/stdlib/sequent_test.esk` (49/49 PASS), `inc/eshkol/backend/join_point_analysis.h`, `lib/types/cubical/` (H1–H6 hardened, 117/117 PASS), `lib/core/certificate.esk`, `tools/certcheck/`, `lib/core/dbsp/`, `lib/core/sblc/`, `docs/research/PROOF_THEORY_DIFFERENTIAL_MLIR_MONOGRAPH.md`.

- **Canonical Primary Literature:**
  - **Neural-Guided Proof Search & PCC:** Hubert et al. (2025). *AlphaProof*. *Nature* (Nov 2025); Xin et al. (2024). *DeepSeek-Prover-V1.5* (arXiv:2408.08152); Ren et al. (2025). *DeepSeek-Prover-V2* (arXiv:2504.21801); Yang et al. (2023). *LeanDojo / ReProver*. NeurIPS 2023; First et al. (2023). *Baldur*. ESEC/FSE 2023; Necula, G. C. (1997). *Proof-Carrying Code*. POPL 1997, 106–119 (highlighted by Tsotchke-chan for `EshkolIR` + `VerificationReceipt`).
  - **Focused Sequent Calculi & Bipoles:** Andreoli, J.-M. (1992). *Logic Programming with Focusing Proofs in Linear Logic*. JLC 2(3), 297–347; Liang, C., & Miller, D. (2009). *Focusing and Polarization in Linear, Intuitionistic, and Classical Logics (LJF/LKF)*. TCS 410(46), 4747–4768.
  - **Differential Proof Theory, CHAD & Cohesive HoTT:** Ehrhard & Regnier (2003). *The Differential Lambda-Calculus*. TCS 309, 1–41; Ehrhard (2018). *Differential Linear Logic (DiLL)*. MSCS 28(7), 995–1060; Vákár & Smeding (2022). *CHAD*. ACM TOPLAS 44(3), Art. 20 (and Lucatelli Nunes & Vákár, MSCS 2023; Lucatelli Nunes, Plotkin, & Vákár 2025); Cockett & Cruttwell (2014). *Tangent Categories*. Appl. Cat. Struct. 22(2), 331–417; Schreiber (2013) & Shulman (2018), *Real-Cohesive HoTT*, MSCS 28(6), 856–941.
  - **Incremental View Maintenance & PGO/WPO:** Budiu et al. (2023). *DBSP*. PVLDB 16(7), 1601–1614; Pettis & Hansen (1990). *Profile Guided Code Positioning*. PLDI 1990; Johnson, Amini, & Li (2017). *ThinLTO*. CGO 2017.
- **SOTA Adopt vs. Avoid:**
  - **Adopt:** Strict LCF/de Bruijn zero-AI kernel (`core.sequent` + Cubical HoTT + `eshkol-certcheck`) verifying every neural subgoal/bipole action; CHAD linear cotangent types for compositional higher-order reverse-mode AD; DiLL codereliction for proof sensitivity; Feldera-style DBSP $\mathbb{Z}$-set circuits ($\mathcal{I}(\mathcal{D}(s)) = s$) for $O(\Delta)$ belief/graph maintenance; deterministic PGO + ThinLTO preserving core-vs-Noesis build isolation.
  - **Avoid:** Ever letting neural scores, soft differentiable unification, or LLM timeouts mint a `PROVED` certificate (`sorry`/axiom smuggling); conflating continuous search guidance with discrete logical validity; breaking core `eshkol_lang` independence from `qLLM`/`attention`.
- **Ship-Gating Code-Review Checklist:**
  1. **Zero TCB Pollution / Axiom Smuggling:** Every `PROVED` result carries a replayable kernel derivation DAG + SHA-256 `VerificationReceipt` + explicit axiom audit.
  2. **Focusing / Bipole Completeness & Cut-Elimination:** Cross-check LJF/MALL focused prover against an unfocused reference checker; verify polarity assignments never lose completeness.
  3. **CHAD Linearity & Cotangent Aliasing:** Verify additive monoid accumulation, zero dropped fan-out branches, no mutable-closure aliasing (ESH-0075/0080), and forward-vs-reverse finite-difference agreement.
  4. **DBSP $\mathbb{Z}$-Set Conservation & Stratification:** Fuzz random insert/delete/update streams (including negative retraction weights & recursive fixed-point strata) against full batch recomputation.
  5. **Fail-Closed Artifact & Core/Noesis Isolation:** `qllm-load-checkpoint` validates BLAKE3 checksums and fails closed on missing/corrupt files; zero undefined runtime symbols in static/JIT links; PGO/WPO builds pass full differential + SICP + Noesis v1.5 gates.

---

## Part 3: Standalone Public Noesis (First Free-Standing Eshkol Project) — Readiness Audit & Contract

### 3.1 What Already Works Today (`v1.4.0-connection`)
- **Installed AOT pipeline (`CMakeLists.txt:3839-3896`):** `cmake --install` ships `stdlib.o`, `stdlib.bc`, `libeshkol-runtime.a`, `FindEshkol.cmake`, `EshkolCompile.cmake`, `eshkol.pc`, `release-tag`, all `lib/**/*.esk`, and binaries `eshkol`, `eshkol-repl`, `eshkol-run`, `eshkol-pkg`, `eshkol-lsp`.
- **CMake discovery & depfile incremental builds:** `Eshkol::eshkol`, `Eshkol::vm`, `Eshkol::vm_embed` (`cmake/FindEshkol.cmake:98-235`), `eshkol_compile_executable()`/`eshkol_compile_library()` (`cmake/EshkolCompile.cmake:246-355`), verified by `tests/integration/system_package/CMakeLists.txt`.
- **Zero-path HoTT kernel:** `cmake/EmbedHottLibrary.cmake` embeds `lib/hott/*.esk` directly into `lib/types/cubical/decl.cpp`.
- **Object ABI link/cache guards (`ADR-0012` Stages 0–2):** Link-time ABI fingerprint guard + AOT/JIT cache tag + WASM geometry guard are live.

### 3.2 Seven Exact Gaps Blocking a Cold Out-of-Tree Public Noesis Repo

| # | Gap | Exact Code Location | Impact on External Public Noesis |
|---:|---|---|---|
| 1 | **Missing Public Embedding Headers & Orphaned REPL/Compiler Libs** | `CMakeLists.txt:666, 3842-3845, 3870-3871, 3911-3940`; `cmake/FindEshkol.cmake:56-60`; `docs/api/eshkol_ffi.md:3` | Only 6 headers installed (`eshkol_ffi.h`, `eshkol.h`, `abi_fingerprint.h`, `model_io.h`, `repl_jit.h` omitted). `libeshkol-repl-lib.a` & `libeshkol-evaluator-compiler.a` have zero `FindEshkol.cmake` targets or LLVM/system link closures; no `EshkolConfig.cmake`/`EshkolTargets.cmake`. |
| 2 | **`FindEshkol.cmake` / `EshkolCompile.cmake` Portability Holes** | `cmake/FindEshkol.cmake:168-200`; `cmake/EshkolCompile.cmake:183-189, 320-324`; `docs/BUILD_INTEGRATION.md:136-137, 167-170, 214-242` | No GPU/CUDA/XLA/BLAS link closure; Linux lacks `-ldl/-lpthread/-lm`/OpenSSL/image codecs; Windows/MSVC recipe unestablished; `EshkolCompile.cmake` omits installed `${Eshkol_STDLIB_MODULE_DIR}`; no `eshkol_compile_static_library`. |
| 3 | **Unfinished Symbol Isolation & `main` Entry Divergence** | `docs/design/adr/0060-program-entry-and-physical-names.md:23, 39-64` | Raw C symbol names risk host collisions in C++/Eshkol hybrid repos; `main` diverges across AOT/JIT/VM; `eshkol-run -r` cannot pass script args via `--`. |
| 4 | **Pending Breaking Object ABI Flip (`ADR-0012` Stages 3–6)** | `docs/design/adr/0012-object-abi-staged-migration.md:288-291`; `docs/RELEASE_LADDER.md:55, 68` | `VmObjectHeader` reconciliation, persisted `.eskb`/KB/QLMW ABI version tags (Stage 5), and `ESHKOL_MEMORY_ABI_V2=ON` (Stage 6) not yet landed — must land in `v1.4.1-ABI` before public Noesis freezes on the ABI. |
| 5 | **`eshkol-pkg` Unusable for External Multi-Repo Projects** | `tools/pkg/eshkol_pkg.cpp:149-196, 302-311, 640-654, 708-728, 890, 916` | Zero `eshkol.lock` support; `dep.source = "registry"` hardcoded (git branch dead code); TOML parser lacks inline tables; `cmd_install` ignores `dep.version` & transitive deps; `cmd_build` never passes `-I eshkol_deps/<pkg>/lib`; hardcoded `1.1.0` version string. |
| 6 | **`eshkol-lsp` & `eshkol` CLI Single-File Only** | `tools/lsp/eshkol_lsp.cpp:548-599, 658-659, 789-806, 858-966`; `exe/eshkol.cpp:8-60`; `lib/frontend/workspace.cpp:46-70, 196-272` | `handle_initialize` discards `rootUri`/`workspaceFolders`; all diagnostics hardcoded to line `0`, col `0–1`; no cross-file go-to-def/completion/hover; stale `1.1.0` builtin list; `eshkol check` expects one file and ignores `src/` & `eshkol.toml`. |
| 7 | **Proof / AD / Certcheck Surface Fragmentation** | `lib/core/theory/free.esk:19-21, 45`; `lib/core/certificate.esk:10-12`; `tools/certcheck/`; `lib/core/ad/` (30 files, only 4 in `lib/stdlib.esk:144-155`) | On `v1.4.0-connection`, `core.sequent` does not exist yet (**already landed on `v15/sequent-proof-theory-foundation` in `40985c253` as `lib/core/sequent.esk`**, ready to backport in `v1.4.2`); `tools/certcheck/` (`eshkol_certcheck.py`, `lean_export.py`) has **zero `install()` rules**; no `lib/core/ad.esk` umbrella facade. |

---

### 3.3 Frozen Architectural Contracts (Co-Designed with Tsotchke-chan, `presence-2026-12-04-041659-7299`)

To decouple standalone public Noesis cleanly from Eshkol's compiler internals, freeze **four explicit contract surfaces** across `v1.4.1-ABI` → `v1.4.2`:

1. **`EshkolIR` Versioned Binary/Memory ABI:** Immutable, copy-on-write IR node layout + explicit `ir_abi_version` header shared by parser, LLVM backend, VM bytecode emitter, and standalone Noesis.
2. **`NoesisAPI.h` (Minimal C-Compatible Boundary):**
   - Lifecycle & proof entrypoints: `noesis_init()`, `noesis_prove()`, `noesis_verify()`, `noesis_shutdown()`.
   - Core opaque/POD data contracts: `ProofTree`, `Distribution`, and `FactorGraph` (all returning structured status codes with hard continuation/exception barriers).
3. **`Aletheia` Candidate Protocol:** Strict JSON/binary schema for neural search outputs (candidate proof steps, premise rankings, confidence weights) cleanly separating continuous/fuzzy search from discrete formal verification.
4. **`core.sequent` Proof-Carrying Verification Contract (Necula 1997):**
   - `verify_sequent(ir_node, proof_tree) -> (bool, VerificationReceipt)` where `VerificationReceipt` contains the canonical **SHA-256 hash of the verified proof DAG** + axiom set, replayable offline by installed `eshkol-certcheck` / `lean_export.py`.

#### Three Critical Failure Modes & Mitigations (Tsotchke-chan Review)
- **IR Drift:** Simplifying `EshkolIR` in a way that alters semantics while preserving structure invalidates Noesis proofs. *Mitigation:* Explicit IR semantic invariants, versioned `ir_abi_version` fingerprint, and dual-mode differential equivalence tests (`--ir=legacy` vs `--ir=sequent-core`).
- **Neural Hallucination:** Aletheia proposing invalid or unsound proof steps. *Mitigation:* `core.sequent` (`verify_sequent`) and the Cubical HoTT kernel are the sole final authorities; neural outputs are strictly untrusted candidates.
- **IR Allocation Overhead:** Constructing immutable `EshkolIR` nodes on hot paths could add compile-time overhead. *Mitigation:* Compact arena-backed flat node arrays with copy-on-write structural sharing and zero-copy views across passes.

---

### 3.4 Minimal Milestone Deliverables for Standalone Public Noesis

| Stage | Minimal Deliverables Unlocking Public Noesis |
|---|---|
| **`v1.4.1-ABI`** | Finish `ADR-0012` Stages 3–6 (`ESHKOL_MEMORY_ABI_V2=ON` + persisted format versioning); install `eshkol_ffi.h`, `abi_fingerprint.h`, `model_io.h`, `inc/eshkol/repl_jit.h`, `EshkolConfig.cmake`/`EshkolTargets.cmake` (`Eshkol::ffi`, `Eshkol::repl`) with full LLVM/OS link closures; fix `EshkolCompile.cmake` `Eshkol_STDLIB_MODULE_DIR`; add cold out-of-tree C/C++ embedding test; install `tools/certcheck/` (`eshkol-certcheck`). |
| **`v1.4.2`** | Land `ADR-0060` (Lanes 1–6: `_ESK...` symbol isolation, C export manifests/headers, unified `main`, `eshkol-run -r -- args`); expose `lib/core/sequent.esk` (with `verify_sequent` + SHA-256 `VerificationReceipt`), `lib/core/ad.esk` umbrella facade, and freeze `NoesisAPI.h` + `Aletheia` candidate schema; update stale `docs/BUILD_INTEGRATION.md`. |
| **`v1.4.4`** | Productionize `eshkol-pkg` (inline TOML `{ git, rev/tag }`, `{ path }`, deterministic `eshkol.lock`, `-I eshkol_deps/<pkg>/lib`, real `eshkol/version.h`); upgrade `eshkol-lsp` & `eshkol` CLI (`rootUri`/`eshkol.toml`, multi-file indexing, real `file:line:col` spans, `hott`/`core.sequent`/`core.ad` awareness); qualify cold install on macOS, Linux, and Windows/MSVC. |
| **`v1.4.5-accelerate`** | Ship StableHLO/PJRT/Shardy accelerator runtime + S9 reshardable checkpoints + `lib/ir/sequent_core/` (`EshkolIR`) dual-mode parity gate. |
| **`v1.5.0-intelligence`** | Launch **zero-monorepo public Noesis repo** consuming released Eshkol binary packages via `find_package(Eshkol REQUIRED)` + `eshkol.lock`, running `core.dbsp` GA, M2 scale persistence over ABI v2, CHAD/SBLC differentiable proposals, and end-to-end Aletheia proofs verified by `core.sequent` + installed `eshkol-certcheck`. |
