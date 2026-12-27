---
kind: explanation
status: current
owner-area: language
since: v1.4.1-connection
sources:
  - inc/eshkol/hir/hir_types.h
  - inc/eshkol/hir/hir.h
  - lib/hir/hir_eraser.cpp
  - lib/hir/hir_verifier.cpp
  - lib/hir/hir_opt.cpp
  - lib/hir/hir_lower_llvm.cpp
  - lib/types/cubical/cubical_internal.h
  - lib/types/cubical/conv.cpp
  - lib/types/cubical/elab.cpp
  - lib/types/cubical/decl.cpp
---
# ADR-0066: `Eshkol-Core` — Polarized Quantitative Sequent IR, Differential Proof Nets (`DiLL`), and Post-Cubical 2LTT HoTT

- **Status:** Proposed
- **Date:** 2026-12-20
- **Decision owners:** Eshkol compiler, type-system, AD, and mathematics maintainers
- **Depends on:** ADR-0000 (unified trajectory), ADR-0001 (OALR), ADR-0002 / ADR-0016 (staged dense AD / typed static reverse), ADR-0004 (quantitative dependent type system), ADR-0005 (programs-as-weights), ADR-0006 (binding-resolved libraries & proper tail calls), ADR-0009 (DBSP & unified differentiation), ADR-0012 (Object ABI v2), ADR-0017 (SBLC), ADR-0041 (`core.monoidal.zx`), ADR-0043 (Cubical HoTT), ADR-0045 (algebraic effects), ADR-0047 (certificates), ADR-0050 (rigorous numerics), ADR-0057 (nested AD), ADR-0061 (Eshkol Verificatum).

## Context

Eshkol already ships a compact Typed HIR substrate (`inc/eshkol/hir/`, `lib/hir/`, 3,746 lines), a Cubical HoTT kernel (`lib/types/cubical/`, 4,142 lines), and four distinct differentiation subsystems across the tree:

1. **Numeric AD** (ADR-0002, ADR-0027, ADR-0057): dual numbers, Taylor towers, and reverse-mode adjoint tapes over $\mathbb{R}/\mathbb{C}/\mathbb{Q}$.
2. **DBSP Incremental Dataflow** (ADR-0009, `lib/core/dbsp.esk`): discrete differentiation $D(s) = s - z^{-1}(s)$ and bilinear join rule $d(A \bowtie B) = (dA \bowtie B_0) + (A_0 \bowtie dB) + (dA \bowtie dB)$ over Z-sets.
3. **SBLC & Resource Certificates** (ADR-0017, `lib/core/sblc/resource.esk`, ADR-0005): formal $\mathbb{Q}$-linear combinations $M \oplus N$ of $\lambda$-terms and differentiable proposals bridging discrete syntax to tensor weights.
4. **ZX-Calculus & Monoidal String Diagrams** (ADR-0041, `lib/core/monoidal/zx.esk`): dagger compact closed graphical calculus with a commutative bialgebra (copy, erase, spider fusion, Hopf) over $\mathbb{Q}(\zeta_n)$.

At the same time, two structural weaknesses remain in the compiler middle-end:

- `lib/hir/hir_eraser.cpp` currently erases every runtime expression's type to `dyn_type()`, discarding static numeric/tensor representations and aliasing proofs before LLVM lowering.
- Separate modules are still spliced at the AST level rather than compiled to versioned binary interfaces (`.eski` + `.o`), making heavy mathematics modules (`core.topos`, `core.simplicial`, `core.groebner`) slow to recompile and preventing linker-enforced encapsulation.

## Decision

Eshkol adopts **`Eshkol-Core`**, a single three-axis proof-theoretic middle-end IR and post-Cubical kernel that unifies all four differentiations, OALR resource safety, delimited control, and Fortran-parity native codegen.

### 1. Axis 1 — Post-Cubical Two-Level HoTT (`Multiplicity 0`)

- **Two-Level Type Theory (2LTT):** Strictly separate the outer/exo universe $\mathcal{U}^{\mathrm{exo}}_\ell$ (`StrictEq` $\equiv^{\mathrm{s}}$, exact OALR/C/Fortran memory layouts, ABI v2 offsets) from the fibrant Cubical universe $\mathcal{U}^{\mathrm{fib}}_\ell$ (`PathP`, `Transp`, `HComp`, `Glue`/`ua`, HITs). Fibrant `J`/`transp` never eliminates into non-fibrant exo types; exo `StrictJ` never applies to fibrant paths.
- **Witness-Checked Observational `hSet` Reflection:** $0$-truncated (`hSet`) equality reduces observationally without `hcomp` overhead. Untrusted certifying oracles (`Oracle::SMT`, `Oracle::Groebner` cofactor tuples $f \equiv^{\mathrm{exact}} \sum q_i g_i$, `Oracle::Interval` outward-rounded rational enclosures) return polynomial-time checkable witnesses verified inside the Trusted Computing Base (`conv.cpp`, `hir_verifier.cpp`, `eshkol_certcheck.py`).
- **Cohesive Modality $\flat$ (Discrete/Exact):** Statically distinguishes exact carriers (`Int64`, `ExactInt`, `ExactRational`, `RingElem<R>`, `Fin n`) from smooth/inexact (`Float64`, `Dual64`, `Jet<T,k>`). Under `--strict-types`, implicit $\flat T \to \mathrm{Float64}$ is a compile-time error.
- **Directed Interval $\mathbb{2}$ (`0 → 1`):** Native directed `Hom_A(x, y)` types (`DLam`, `DApp`) for `core.category`, `core.topos`, `core.effective`, and OALR region lifetime ordering $r_1 \sqsubseteq r_2$.
- **Elaboration & Termination:** Miller pattern-unification metavariables (`{m k n : Nat}`) in `elab.cpp`; lexicographic structural termination checking in `decl.cpp`; deterministic fuel bounds in `conv.cpp`.

### 2. Axis 2 — Polarized Quantitative Sequent IR ($\bar\lambda\mu\tilde\mu_Q$ + Focusing)

- **Producers, Coterms, and Cuts:** Upgrade Typed HIR (`inc/eshkol/hir/`) to a polarized quantitative sequent calculus ($\bar\lambda\mu\tilde\mu_Q$) with explicit producers ($v$), consumers/coterms ($e = \tilde\mu x. c$), and cuts $\langle v \mid e \rangle$.
- **Polarity ($\oplus$ vs. $\ominus$):** Positive types ($A \otimes B, A \oplus B, !A$, unboxed scalars/tensors) are Call-by-Value (unboxed, register-allocated LLVM fast path). Negative types ($A \multimap B, A \& B, ?A$, closures, thunks, codata streams, `blc-normal` of ADR-0005) are Call-by-Name/Need. Explicit shifts ($\uparrow, \downarrow$) expose every boxing/thunk boundary so cut elimination removes accidental boxing.
- **Unified Coterms ($\tilde\mu$):** Join points, verified proper tail calls (ADR-0006), delimited continuations & algebraic effect handlers (ADR-0030, ADR-0045), linear resource destructors (ADR-0001, ADR-0055, ADR-0056), and reverse-mode AD adjoints (ADR-0002, ADR-0016) are all represented as coterms.
- **Focusing (`LJF`/`LKF`):** Maximal chains of synchronous/asynchronous connectives collapse into synthetic connectives (maximal fused basic blocks in `hir_opt.cpp` and pruned proof search in `core.reasoning`).
- **QTT Multiplicity Semiring $\{0, 1, \mathrm{aff}, \omega\}$:** `0` (`Erased`) is deleted completely by `hir_eraser.cpp`; `1` (`Linear`) enforces no-cloning and emits LLVM `noalias` + safe in-place mutation; `aff`/`Borrow` emits `noalias readonly` / `noalias`; `ω` is unrestricted.

### 3. Axis 3 — Differential Proof Theory (`DiLL` / Differential Proof Nets / `CRDC`)

- **Differential Linear Logic (Ehrhard–Regnier):** Extend the linear/graded fragment of `Eshkol-Core` with co-weakening ($1 \to {!A}$), co-contraction (${!A} \otimes {!A} \to {!A}$), and co-dereliction ($A \to {!A}$) over any `core.ring` / change-action carrier $R$. Cut elimination of co-dereliction against contraction, weakening, and promotion yields the Leibniz rule, zero rule, chain rule, and resource-calculus Taylor expansion directly as proof transformations.
- **One Pass (`lib/hir/hir_diff_net.cpp`), Four Specializations:**
  1. **Forward AD (`JVP` / $D_k$ Taylor jets):** Co-dereliction on producers over $\mathbb{R}/\mathbb{C}/\mathbb{Q}$ or validated Taylor-model rings (ADR-0050).
  2. **Reverse AD (`VJP` / staged dense kernels):** Linear transposition ($f^\dagger : B^\bot \multimap A^\bot$) onto coterms $\tilde\mu$, eliminating runtime tapes on static regions and unifying nested AD across JIT/AOT/VM (ADR-0057).
  3. **DBSP `IncrementalizePass` (ADR-0009):** Discrete/change-action differential net over Z-sets.
  4. **SBLC Resource Taylor Expansion (ADR-0017/0005) & ZX Circuit Gradients (ADR-0041):** Formal $R$-linear sums of multilinear proof nets bridging BLC syntax to tensor weights and exact symbolic gradients of ZX diagrams over $\mathbb{Q}(\zeta_n)$.
- **Stdlib & Verificatum Integration:** `core.logic.sequent` (`LJF`/`LKF` focused prover) and `core.logic.dill` (Danos–Regnier correctness checker, differential cut elimination, Verificatum / Lean 4 certificate export).

### 4. Representation-Preserving Erasure, Separate Compilation (`.eski` + `.o`), and Fortran-Parity Codegen

- **`lib/hir/hir_eraser.cpp`:** Replace blanket erasure to `dyn_type()` with representation-preserving erasure that deletes `0`-graded proofs/indices while preserving `Exo` unboxed types and `noalias`/`readonly`/`align 16` qualifiers.
- **Separate Compilation (`.eski` + `.o`):** Add `inc/eshkol/frontend/module_interface.h` and `lib/frontend/module_interface.cpp` storing ABI-fingerprinted binary interfaces paired with cached `.o`/`.eskb` artifacts, eliminating AST splicing and cutting heavy math recompiles to <1s.
- **Fortran-Parity LLVM Lowering & Interop:** Worker/wrapper unboxing, induction/accumulator unboxing, HIR elementwise tensor fusion, bounds-check elimination from `0`-graded proofs, `--emit-c-header` / `--emit-fortran-mod` (`ISO_C_BINDING`), and zero-copy `eshkol_tensor_view_t` (`CFI_cdesc_t`/DLPack compatible).

## Phased Delivery & Release Alignment

1. **Phase 1 (`v1.4.1-ABI` / `v1.4.2`):** Clean zero-warning build, modular `cmake/`, ICC `production-audit` → `PASS`, `.eski`+`.o` separate compilation cache, cold Embedding SDK.
2. **Phase 2 (`v1.4.2` / `v1.4.3`):** Polarized Sequent HIR ($\bar\lambda\mu\tilde\mu_Q$), 2LTT, QTT (`0/1/ω`), cohesive $\flat$, representation-preserving `HirEraser`, `--strict-types`.
3. **Phase 3 (`v1.4.4` / `v1.5.0`):** Cut-elimination optimizer, Fortran-parity LLVM codegen (`FileCheck` IR/ASM gate + `gfortran -O3` benchmark suite), native PGO.
4. **Phase 4 (`v1.4.2`–`v1.6.0`):** `lib/hir/hir_diff_net.cpp` (DiLL / CRDC engine unifying numeric JVP/VJP/$D_k$, nested 3-engine AD, DBSP `IncrementalizePass`, SBLC resource Taylor expansion, ZX circuit gradients).
5. **Phase 5 (`v1.6.0`–`v1.9.0`):** Post-Cubical `(define-proof ...)` with pattern unification & termination, observational `hSet` + TCB witness verification (`SMT`, `Groebner`, `Interval`), directed $\mathbb{2}$, `core.logic.{sequent,dill}`.
6. **Phase 6 (`v1.8.0`–`v2.0-starlight`):** Default HIR cutover (core AST 113 → ~25 ops), zero-copy C/Fortran interop, unified `differentiate` + typed-static-reverse (`#216`), quantum `QReg<n>` on QTT `1`, and Lean 4 mechanized `Eshkol-Core` soundness in `verification/lean-kernel/`.

## Soundness Negative Controls (Fail-Closed Gates)

Every phase requires explicit negative control tests that MUST be rejected:
1. QTT `0` erasure leakage into runtime values or control flow.
2. QTT `1` linear aliasing or qubit/handle cloning.
3. 2LTT UIP collapse (`StrictJ` on a fibrant `Path`, or unregistered `transp` into `Exo`).
4. DiLL proof net violating Danos–Regnier acyclicity/connectedness.
5. Forged Gröbner cofactor, Farkas proof, or rational interval enclosure.
6. Implicit $\flat$ exact-to-inexact demotion under `--strict-types`.
7. Non-structurally-recursive term in a type position.
8. Dual-ABI regression on either OALR ABI v1 or ABI v2.
