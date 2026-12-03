# ADR-0066: Sequent Proof Theory, Join Points, and Focused Proof Search (v1.5 Foundation)

- **Status:** Proposed (v1.5 groundwork)
- **Date:** 2026-12-02
- **Applies to:** Eshkol v1.5+ (`inc/eshkol/backend/join_point_analysis.h`, `lib/core/sequent.esk`, `lib/backend/autodiff_codegen.cpp`, `docs/design/adr/0004-type-system-trajectory.md`, `docs/design/adr/0049-neuro-symbolic-bridge.md`, `docs/design/adr/0056-linear-handle-typestate.md`, `docs/design/adr/0057-nested-differentiation-in-every-mode.md`, `docs/design/adr/0061-eshkol-verificatum.md`) and Noesis (`Aletheia`, `Mneme`, `core/proof_tree.esk`)

---

## Context

Between 2016 and 2026, structural proof theory and sequent calculus matured from theoretical pearls into practical foundations for both compilers and neuro-symbolic theorem provers:

1. **Sequent Calculus & Join Points in Compilers:** Downen, Maurer, Ariola, and Peyton Jones (ICFP 2016; PLDI 2017) demonstrated that while a full GHC-style *Sequent Core* rewrite carries high parity-churn cost, extracting **explicit join points** (tail-only continuations) captures the largest control-flow and zero-allocation wins directly inside an existing direct-style compiler. More recently, Binder et al. (ICFP 2024) and Schuster, Müller, Ostermann, and Brachthäuser (OOPSLA 2025, *"Compiling Classical Sequent Calculus to Stock Hardware"*) showed that polarized $\bar{\lambda}\mu\tilde{\mu}$ IRs can lower directly to stock hardware with competitive performance.
2. **Linear Call-by-Push-Value (LCBPV) & Region Memory:** Treating memory regions, handles, and one-shot continuations as linear resources unifies OALR deterministic arenas (`with-region`), `--strict-resources` (ADR-0056), algebraic effect handlers (ADR-0045), and Quantitative Type Theory (ADR-0004).
3. **Dialectica & Differential Linear Logic for Reverse-Mode AD:** Kerjean and Pédrot (2024) showed that Gödel's Dialectica interpretation corresponds directly to reverse-mode automatic differentiation (a forward primal map paired with a linear backward cotangent map), offering a static alternative to ad-hoc runtime tag deferral for nested differentiation (ADR-0057).
4. **Focused Sequent Calculi (LJF / LKF / MALL) for Neuro-Symbolic Theorem Proving:** Andreoli (1992) and Liang & Miller (2009) proved that cut-free sequent proofs factor into alternating **deterministic asynchronous inversion phases** (zero branching) and **synchronous Decide/Focus phases**. For Noesis's `Aletheia` theorem prover and RLVR self-play, focusing collapses irrelevant rule-order permutations so neural policies intervene *only* at Decide/Focus points while inversion runs deterministically in compiled Eshkol.

## Decision

We adopt a **phased, surgical v1.5 proof-theoretic roadmap** rather than a disruptive rewrite of Eshkol's production LLVM backend:

1. **Pillar 1 — Focused Sequent Calculus Kernel (`core.sequent`):**
   Ship a pure-Eshkol, zero-dependency focused sequent calculus library (`lib/core/sequent.esk`) supporting polarized intuitionistic (**LJF**) and multiplicative-additive linear (**MALL**) logic, deterministic asynchronous inversion, a pluggable synchronous **Decide oracle** (for Noesis `Aletheia` neural/salience guidance), and an **independent cut-free proof checker** (`seq-check-proof`) matching Noesis Invariant I-8 and Eshkol Verificatum (ADR-0061).
2. **Pillar 2 — Join-Point Analysis & Lowering (`inc/eshkol/backend/join_point_analysis.h`):**
   Introduce a standalone LLVM IR analysis identifying internal tail-only join-point procedures (no address-taken escapes, all call sites in tail position) alongside `builder_specialize.h` (PRs #987/#988), paving the way for zero-allocation SSA `br`/PHI lowering of `letrec` state machines, `guard` handlers, and one-shot algebraic effect handlers in v1.5.
3. **Pillar 3 — Dialectica AD & Linear CBPV Regions (v1.5–v1.6):**
   Incrementally layer static linear-cotangent typing onto `autodiff_codegen.cpp` and unify OALR regions with ADR-0056 linear typestate under QTT quantities (ADR-0004). Reserve any full polarized $\bar{\lambda}\mu\tilde{\mu}$ mid-end IR unifying LLVM and VM lowering for v1.6+.

## Consequences

- **Zero risk to v1.4.0-connection:** All groundwork lives on `v15/sequent-proof-theory-foundation` and adds no runtime overhead or codegen churn to the v1.4.0 release.
- **Immediate bridge to Noesis:** `core.sequent` is immediately consumable by Noesis `Aletheia` as a focused proof-search kernel with pluggable neural Decide hooks and independently verified cut-free proof trees.
- **Composable compiler optimization:** `join_point_analysis.h` builds cleanly on `--specialize-known-procs` without requiring a rewrite of `llvm_codegen.cpp`.
