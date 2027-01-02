---
kind: explanation
status: current
owner-area: types
since: v1.0.0
sources:
  - inc/eshkol/eshkol.h
  - inc/eshkol/types/hott_types.h
  - inc/eshkol/types/type_relation.h
  - lib/types/type_checker.cpp
---
# Type System in Eshkol

## Table of Contents

- [Overview](#overview)
- [Runtime Type System](#runtime-type-system)
  - [Tagged Value Representation](#tagged-value-representation)
  - [Immediate Types](#immediate-types)
  - [Consolidated Pointer Types](#consolidated-pointer-types)
  - [Object Header System](#object-header-system)
  - [Exactness and Numeric Flags](#exactness-and-numeric-flags)
- [HoTT Compile-Time Type System](#hott-compile-time-type-system)
  - [Theoretical Foundations](#theoretical-foundations)
  - [Universe Hierarchy](#universe-hierarchy)
  - [Dependent Function Types (Pi-Types)](#dependent-function-types-pi-types)
  - [Dependent Pair Types (Sigma-Types)](#dependent-pair-types-sigma-types)
  - [Identity and Path Types](#identity-and-path-types)
  - [Sum Types (Coproducts)](#sum-types-coproducts)
  - [Type Expression Syntax](#type-expression-syntax)
- [Bidirectional Type Checking](#bidirectional-type-checking)
  - [Synthesis Mode](#synthesis-mode)
  - [Checking Mode](#checking-mode)
  - [Constraint Generation and Unification](#constraint-generation-and-unification)
  - [Which Forms Are Synthesized](#which-forms-are-synthesized)
  - [Inferred Slots: Loop Parameters and Recursive Results](#inferred-slots-loop-parameters-and-recursive-results)
- [Gradual Typing Semantics](#gradual-typing-semantics)
  - [Consistency Relation](#consistency-relation)
  - [The Type Relation](#the-type-relation)
  - [Cast Insertion](#cast-insertion)
  - [Practical Implications](#practical-implications)
- [Numeric Type Hierarchy](#numeric-type-hierarchy)
  - [Scheme Numeric Tower](#scheme-numeric-tower)
  - [Arithmetic Promotion Rules](#arithmetic-promotion-rules)
- [Ownership and Linearity](#ownership-and-linearity)
  - [Linear Types](#linear-types)
  - [Borrow Checking](#borrow-checking)
- [Dependent Dimension Tracking](#dependent-dimension-tracking)
- [Type Annotations](#type-annotations)
- [Implementation Details](#implementation-details)
- [See Also](#see-also)

---

## Overview

Eshkol features a **four-layer type architecture** that unifies runtime efficiency, compile-time
safety, algebraic extensibility, and mathematical expressiveness:

1. **Runtime layer**: 16-byte tagged values with 8-bit type discriminators and OALR Object Memory ABI v2 32-byte, 16-byte-aligned object headers (default since v1.4.1; legacy 8-byte v1 headers available via `-DESHKOL_MEMORY_ABI_V2=OFF`) for heap-allocated data. Every value is self-describing at runtime. This lets polymorphic dispatch happen without separate type metadata.

2. **Compile-time HoTT layer**: A Homotopy Type Theory (HoTT) type system with a universe
   hierarchy, dependent function types (Pi-types), dependent pair types (Sigma-types),
   refinements (`ADR-0044`), algebraic effects (`ADR-0045`), structural/session types
   (`ADR-0046`), and computing Cubical HoTT identity/path types (`ADR-0043`). Type checking is
   bidirectional (synthesis and checking modes) and gradual by default, with fatal static
   enforcement under `--strict-types` and `--strict-resources`.

3. **Dependent dimension layer**: Compile-time value tracking for array dimensions, tensor
   shapes, and bounds checking. Values known at compile time (CTValues) flow through the type
   system to enable static verification of matrix multiplication dimensions, tensor reshapes,
   and index bounds.

4. **Zero-LLVM `Eshkol-Core` HIR layer (since v1.4.1)**: exposes Polarized quantitative sequent IR (`ADR-0066`), cohesive `♭`, and Danos–Regnier proof-net verification (`inc/eshkol/hir/`, `lib/hir/`), laying the compiler-IR foundation for post-v1.4.1 type classes, parent-indexed ring carriers, and cohesive/synthetic differential types.

**Implementation:**

| Component | File | Lines | Purpose |
|-----------|------|-------|---------|
| Runtime Types | [eshkol.h](../../inc/eshkol/eshkol.h) | 4,135 | Type tags, struct definitions, macros |
| HoTT Environment | [hott_types.cpp](../../lib/types/hott_types.cpp) | ~1,390 | Universe hierarchy, subtyping, type nodes |
| Type Checker | [type_checker.cpp](../../lib/types/type_checker.cpp) | 3,958 | Bidirectional checking, constraint solving |
| Type Relation | [type_relation.cpp](../../lib/types/type_relation.cpp) | 523 | Central gradual relation (ADR-0013) |
| Dependent Types | [dependent.cpp](../../lib/types/dependent.cpp) | 534 | Compile-time value tracking, dimension checks |
| Zero-LLVM HIR Type Classes | [`lib/hir/typeclass*.cpp`](../../lib/hir/) | 42,792 (`lib/hir/` total) | Kinded classes, instances, solver, generalization, `FlowEnv` |
| LLVM Type Gen | [type_system.cpp](../../lib/backend/type_system.cpp) | 187 | Type-to-LLVM-type mapping |

---

## Runtime Type System

### Tagged Value Representation

Every Eshkol value at runtime is a **16-byte tagged value** (`eshkol_tagged_value_t`). The
structure packs a type discriminator, flags, and an 8-byte data payload into a cache-friendly
layout:

```c
typedef struct eshkol_tagged_value {
    uint8_t  type;       // Value type discriminator (0-255)
    uint8_t  flags;      // Exactness, port direction, etc.
    uint16_t reserved;   // Reserved for future use
    uint32_t padding;    // Alignment padding
    union {
        int64_t  int_val;    // Integer data
        double   double_val; // Floating-point data
        uint64_t ptr_val;    // Pointer to heap object
        uint64_t raw_val;    // Raw bit manipulation
    } data;
} eshkol_tagged_value_t;  // 16 bytes total
```

**LLVM struct type:** The data field sits at **index 4** (not 3) within `{i8, i8, i16, i32, i64}`. This placement is critical for correct `ExtractValue` / `InsertValue` operations in codegen.

**Memory layout:**

```
Offset  Size  Field         Description
------  ----  -----         -----------
0       1     type          Type discriminator (eshkol_value_type_t)
1       1     flags         Exactness, port flags, etc.
2       2     reserved      Reserved for future use
4       4     padding       Alignment to 8-byte boundary
8       8     data          Union: int64 | double | pointer
------  ----
Total:  16 bytes
```

### Immediate Types

Types 0-7 store data directly in the tagged value (no heap allocation required):

| Tag | Constant | Description | Data Field |
|-----|----------|-------------|------------|
| 0 | `ESHKOL_VALUE_NULL` | Empty list `()` / null | Unused |
| 1 | `ESHKOL_VALUE_INT64` | 64-bit signed integer | `data.int_val` |
| 2 | `ESHKOL_VALUE_DOUBLE` | IEEE 754 double-precision float | `data.double_val` |
| 3 | `ESHKOL_VALUE_BOOL` | Boolean `#t` / `#f` | `data.int_val` (0 or 1) |
| 4 | `ESHKOL_VALUE_CHAR` | Unicode character | `data.int_val` (codepoint) |
| 5 | `ESHKOL_VALUE_SYMBOL` | Interned symbol | `data.int_val` (symbol ID) |
| 6 | `ESHKOL_VALUE_DUAL_NUMBER` | Forward-mode AD dual number | `data.ptr_val` -> `{value, derivative}` |
| 7 | `ESHKOL_VALUE_COMPLEX` | Complex number | `data.ptr_val` -> `{real, imag}` |
| 10 | `ESHKOL_VALUE_LOGIC_VAR` | Logic variable (`?x`) | `data.int_val` (variable ID) |

### Consolidated Pointer Types

Types 8-9 are **consolidated pointer types**. The `data.ptr_val` field points to a heap-allocated object, which has an 8-byte header prepended at offset -8 from the data pointer. The subtype field of this header distinguishes the specific data structure.

#### HEAP_PTR (Type 8) — Data Structures

| Subtype | Constant | Description | Element Size |
|---------|----------|-------------|--------------|
| 0 | `HEAP_SUBTYPE_CONS` | Cons cell (pair) | 32 bytes (two tagged values) |
| 1 | `HEAP_SUBTYPE_STRING` | UTF-8 string | Variable (length-prefixed) |
| 2 | `HEAP_SUBTYPE_VECTOR` | Heterogeneous vector | 16 bytes per element (tagged values) |
| 3 | `HEAP_SUBTYPE_TENSOR` | N-dimensional numeric tensor | 8 bytes per element (int64 bitpatterns of doubles) |
| 4 | `HEAP_SUBTYPE_MULTI_VALUE` | Multiple return values | Variable |
| 5 | `HEAP_SUBTYPE_HASH` | Hash table (FNV-1a) | Variable |
| 6 | `HEAP_SUBTYPE_EXCEPTION` | Exception object | Variable |
| 7 | `HEAP_SUBTYPE_RECORD` | User-defined record | Variable |
| 8 | `HEAP_SUBTYPE_BYTEVECTOR` | Raw byte vector (R7RS) | 1 byte per element |
| 9 | `HEAP_SUBTYPE_PORT` | I/O port | Variable |
| 10 | `HEAP_SUBTYPE_SYMBOL` | Interned symbol (heap) | Variable |
| 11 | `HEAP_SUBTYPE_BIGNUM` | Arbitrary-precision integer | Variable (limb array) |
| 12 | `HEAP_SUBTYPE_SUBSTITUTION` | Logic substitution map | Variable |
| 13 | `HEAP_SUBTYPE_FACT` | Logic fact (predicate + args) | Variable |
| 15 | `HEAP_SUBTYPE_KNOWLEDGE_BASE` | Knowledge base (fact collection) | Variable |
| 16 | `HEAP_SUBTYPE_FACTOR_GRAPH` | Factor graph (probabilistic inference) | Variable |
| 17 | `HEAP_SUBTYPE_WORKSPACE` | Global workspace (cognitive competition) | Variable |
| 18 | `HEAP_SUBTYPE_PROMISE` | Lazy promise (delay/force) | Variable |
| 19 | `HEAP_SUBTYPE_RATIONAL` | Exact rational (numerator/denominator) | Variable |

#### CALLABLE (Type 9) — Function-Like Objects

| Subtype | Constant | Description |
|---------|----------|-------------|
| 0 | `CALLABLE_SUBTYPE_CLOSURE` | Compiled closure (function pointer + captured environment) |
| 1 | `CALLABLE_SUBTYPE_LAMBDA_SEXPR` | Lambda as data (homoiconic S-expression) |
| 2 | `CALLABLE_SUBTYPE_AD_NODE` | Autodiff computational graph node |
| 3 | `CALLABLE_SUBTYPE_PRIMITIVE` | Built-in primitive function |
| 4 | `CALLABLE_SUBTYPE_CONTINUATION` | First-class continuation (call/cc) |

### Object Header System

Every heap-allocated object has an **8-byte header at offset -8** from the data pointer:

```c
typedef struct eshkol_object_header {
    uint8_t  subtype;    // Type-specific subtype (0-255)
    uint8_t  flags;      // GC mark, linear, borrowed, etc.
    uint16_t ref_count;  // Reference count (0 = not ref-counted)
    uint32_t size;       // Object size in bytes (excluding header)
} eshkol_object_header_t;  // 8 bytes
```

**Object flags:**

| Flag | Constant | Purpose |
|------|----------|---------|
| `0x01` | `ESHKOL_OBJ_FLAG_MARKED` | GC mark bit (arena cleanup) |
| `0x02` | `ESHKOL_OBJ_FLAG_LINEAR` | Linear type (consume exactly once) |
| `0x04` | `ESHKOL_OBJ_FLAG_BORROWED` | Currently borrowed (temporary access) |
| `0x08` | `ESHKOL_OBJ_FLAG_CONSUMED` | Linear value has been consumed |
| `0x10` | `ESHKOL_OBJ_FLAG_SHARED` | Reference-counted shared object |
| `0x20` | `ESHKOL_OBJ_FLAG_WEAK` | Weak reference |
| `0x40` | `ESHKOL_OBJ_FLAG_PINNED` | Pinned in memory (no relocation) |
| `0x80` | `ESHKOL_OBJ_FLAG_EXTERNAL` | External resource (needs cleanup) |

### Exactness and Numeric Flags

Scheme's R7RS standard distinguishes **exact** (integer, rational, bignum) from **inexact**
(floating-point) numbers. Eshkol encodes this in the `flags` byte:

```c
#define ESHKOL_VALUE_EXACT_FLAG    0x10  // Exact number
#define ESHKOL_VALUE_INEXACT_FLAG  0x20  // Inexact number
```

Port types reuse the flags byte for direction:

```c
#define ESHKOL_PORT_INPUT_FLAG     0x10  // Input port
#define ESHKOL_PORT_OUTPUT_FLAG    0x40  // Output port
#define ESHKOL_PORT_BINARY_FLAG    0x04  // Binary (vs. textual) port
```

Port type checks use bitwise AND: `(type_tag & 0x50) != 0` to detect any port flag bits,
because ports have type `ESHKOL_VALUE_HEAP_PTR | flag_bits`.

---

## HoTT Compile-Time Type System

### Theoretical Foundations

Eshkol's compile-time type system draws from **Homotopy Type Theory** (HoTT), a foundation
of mathematics that unifies type theory with homotopy theory. In HoTT, types are interpreted
as spaces, terms as points in those spaces, and equality proofs as paths between points.
This foundation provides:

- **Universe hierarchy**: a stratified tower of type universes avoiding Russell's paradox
- **Dependent types**: types that depend on values, enabling dimension-indexed tensors
- **Path types**: proofs of equality that can be transported along type families
- **Proof erasure**: propositions (proofs) carry no runtime cost

Eshkol implements a **practical subset** of HoTT suitable for scientific computing: the universe hierarchy organises types, dependent function types (Pi-types) model dimension-polymorphic operations, and path types provide a foundation for type equality reasoning. Proofs are erased at compile time (they inform optimisation but incur zero runtime overhead).

**Key references:**
- The HoTT Book (Univalent Foundations Program, 2013) — formal foundations
- Siek & Taha (2006) — gradual typing integration
- Pierce (2002) — bidirectional type checking

### Universe Hierarchy

Types in Eshkol are organised into a cumulative hierarchy of **universes**:

```
U₀ : U₁ : U₂ : ... : Uω
```

**Cumulativity:** If `Γ ⊢ A : Uₙ` then `Γ ⊢ A : Uₙ₊₁`. Every type at level n is also a type at level n+1. This ensures that functions operating on types can accept types from any lower universe.

**Universe contents:**

| Universe | Contents | Examples |
|----------|----------|----------|
| U₀ | Ground types (base values) | `Integer`, `Real`, `Boolean`, `String`, `Char`, `Symbol`, `Null`, `Complex`, `BigInt`, `Natural` |
| U₁ | Type constructors (parameterized types) | `List<T>`, `Vector<T>`, `Tensor<T>`, `Pair<A,B>`, `(-> A B)`, `DualNumber`, `ADNode`, `HashTable` |
| U₂ | Propositions (proof types, erased at runtime) | `Eq<A,a,b>`, `LessThan<a,b>`, `Bounded<n,lo,hi>`, `Subtype<A,B>` |
| Uω | Universe-polymorphic operations *(target: v1.3+)* | Polymorphic combinators that work across universe levels |

Universes U₀–U₂ are realised by the type checker, and `(universe n)` names the universe at any level `n` (ADR 0042): `(universe n)` lives in `(universe n+1)`, so the hierarchy is predicative. The Uω row records the intended elaboration target for universe-polymorphic operations and is not exercised by the inference engine.

**Checking universes.** A `define-type` family parameter declared with a universe sort, `(a : (universe k))`, accepts a type whose universe is at most `k` due to cumulativity. The formation rules below compute the universe of a type over the levels at which the nominal types are registered. When `(universe 0)` is passed where `(universe 0)` is required, the predicativity check triggers a compile-time error:

```scheme
(define-type (Box (a : (universe 0))) (list a))
(define (open-box (b : (Box (universe 0)))) b)
;; [ERROR] Type error: ill-formed type: universe inconsistency: argument 1 of Box,
;;   (universe 0), lives in (universe 1), but parameter a ranges over (universe 0)
```

**Formation rule:**

```
            Γ ⊢ A : Uᵢ
    ────────────────────── (Cumulativity)
         Γ ⊢ A : Uᵢ₊₁
```

**Implementation:** Each type is represented as a `TypeNode` with a `TypeId` which contains a universe level. The type environment ([hott_types.cpp](../../lib/types/hott_types.cpp)) registers ~35 builtin types across U₀-U₂. IDs 0-999 are reserved for builtins, while 1000+ are for user-defined types.

### Dependent Function Types (Pi-Types)

A **dependent function type** `Π(x:A).B(x)` defines functions where the return type depends on the input value. If B does not depend on x, this reduces to the ordinary function type `A → B`.

**Formation:**

```
    Γ ⊢ A : Uᵢ      Γ, x:A ⊢ B : Uⱼ
    ─────────────────────────────────── (Π-formation)
         Γ ⊢ Π(x:A).B : U_max(i,j)
```

**Introduction (lambda abstraction):**

```
         Γ, x:A ⊢ b : B
    ──────────────────────── (Π-introduction)
     Γ ⊢ λx.b : Π(x:A).B
```

**Elimination (function application):**

```
    Γ ⊢ f : Π(x:A).B      Γ ⊢ a : A
    ──────────────────────────────────── (Π-elimination)
            Γ ⊢ f(a) : B[a/x]
```

**Computation (beta-reduction):**

```
    (λx.b)(a) ≡ b[a/x]
```

**Eshkol implementation:** a Pi type is a term of the core term language
([type_term.h](../../inc/eshkol/types/type_term.h), ADR 0042): an n-ary telescope whose
domains may mention the earlier binders and whose codomain may mention all of them. A Pi that
does not depend on its binders is the ordinary function signature (`PiType` in
[hott_types.h](../../inc/eshkol/types/hott_types.h)). It is written `(Pi ((x : A) ...) B)`, or
arises from a definition whose annotations name earlier parameters. Application is the
elimination rule above: the arguments' index terms are substituted for the binders, so
`(replicate 3 1.5)` has type `(vector real 3)`. An index variable no parameter binds (the `n` of
`dot` below) is an implicit binder, solved at each call by unification.

**Example — dimension-dependent functions:**

```scheme
;; replicate : (Pi ((n : integer) (x : real)) (vector real n))
(define (replicate (n : integer) (x : real)) : (vector real n)
  (make-vector n x))

;; dot : for every n, (vector real n) -> (vector real n) -> real
(define (dot (u : (vector real n)) (v : (vector real n))) : real ...)
(dot (vector 1.0 2.0 3.0) (vector 4.0 5.0))
;; [ERROR] Type error: argument 2 of 'dot': expected (vector Float64 3), got (vector Value 2)
```

### Dependent Pair Types (Sigma-Types)

A **dependent pair type** `Σ(x:A).B(x)` represents pairs where the type of the second
component depends on the value of the first. When B does not depend on x, this reduces
to the ordinary product type `A × B`.

**Formation:**

```
    Γ ⊢ A : Uᵢ      Γ, x:A ⊢ B : Uⱼ
    ─────────────────────────────────── (Σ-formation)
         Γ ⊢ Σ(x:A).B : U_max(i,j)
```

**Introduction (pair construction):**

```
    Γ ⊢ a : A      Γ ⊢ b : B[a/x]
    ──────────────────────────────── (Σ-introduction)
       Γ ⊢ (a, b) : Σ(x:A).B
```

**Elimination (projections):**

```
         Γ ⊢ p : Σ(x:A).B
    ────────────────────────── (Σ-elim-1)
          Γ ⊢ π₁(p) : A

         Γ ⊢ p : Σ(x:A).B
    ────────────────────────────── (Σ-elim-2)
       Γ ⊢ π₂(p) : B[π₁(p)/x]
```

**Eshkol implementation:** A Sigma type is a term of the core term language (ADR 0042), written `(Sigma ((x : A) ...) B)`. Its values are pairs. Construction is checked component by component. `(cons a b)` against `Σ(x:A).B` checks `a` against `A` and `b` against `B[a/x]`. The first projection `(car p)` has type `A`. The second `(cdr p)` has type `B[(car p)/x]` when `p` is a stable variable.

**Example — existential type (length-indexed vector):**

```scheme
;; "A vector of some length n, bundled with that length"
(: sized (Sigma ((n : integer)) (vector real n)))
(define sized (cons 3 (vector 1.0 2.0 3.0)))

(define (payload (p : (Sigma ((n : integer)) (vector real n)))) : (vector real (car p))
  (cdr p))
```

### Identity and Path Types

In HoTT, an **identity type** (or **path type**) `Id_A(a, b)` represents a proof that two
terms `a` and `b` of type `A` are equal. A term `p : Id_A(a, b)` is a "path" from `a` to `b`
in the space `A`.

**Formation:**

```
    Γ ⊢ A : Uᵢ      Γ ⊢ a : A      Γ ⊢ b : A
    ─────────────────────────────────────────────── (Id-formation)
                Γ ⊢ Id_A(a, b) : Uᵢ
```

**Introduction (reflexivity):**

```
          Γ ⊢ a : A
    ───────────────────── (reflexivity)
     Γ ⊢ refl_a : Id_A(a, a)
```

**Elimination (transport / path induction):**

Given `p : Id_A(a, b)` and a type family `P : A → U`, we obtain:

```
    Γ ⊢ p : Id_A(a, b)      Γ ⊢ P : A → Uⱼ
    ────────────────────────────────────────── (transport)
           Γ ⊢ p* : P(a) → P(b)
```

Transport allows "moving" a proof of `P(a)` to a proof of `P(b)` along the path `p`.

**Eshkol implementation:** Path types are represented with `HOTT_TYPE_PATH` kind in the type expression AST. They are used at the U₂ (proposition) level and are **erased at runtime** (they exist only to guide type checking and optimisation).

**Example — type-safe vector operations:**

```scheme
;; The type system tracks that reshape preserves total element count:
;; If v has shape (m, n), then reshape(v, (m*n,)) has shape (m*n,)
;; Path type: Id_Nat(m*n, length(reshape(v, (m*n,))))
```

### Sum Types (Coproducts)

A **sum type** (coproduct) `A + B` represents a value that is **either** of type `A` or
type `B`, with injection functions distinguishing the variants.

**Formation:**

```
    Γ ⊢ A : Uᵢ      Γ ⊢ B : Uⱼ
    ───────────────────────────── (+-formation)
       Γ ⊢ A + B : U_max(i,j)
```

**Introduction:**

```
        Γ ⊢ a : A                    Γ ⊢ b : B
    ─────────────────── (inl)    ─────────────────── (inr)
     Γ ⊢ inl(a) : A + B          Γ ⊢ inr(b) : A + B
```

**Elimination (case analysis):**

```
    Γ ⊢ s : A + B    Γ, x:A ⊢ c₁ : C    Γ, y:B ⊢ c₂ : C
    ──────────────────────────────────────────────────────── (case)
                      Γ ⊢ case(s, c₁, c₂) : C
```

**Eshkol builtins:** `inject-left`, `inject-right`, `sum-tag`, `sum-value`, `left?`, `right?`

```scheme
(define result (inject-left 42))   ; Left variant
(sum-tag result)                    ; => 0
(sum-value result)                  ; => 42
(left? result)                      ; => #t
```

### Type Expression Syntax

Eshkol's type expression grammar covers all HoTT constructs:

```scheme
;; Primitive types (U₀)
integer        ; 64-bit signed integer (exact)
real           ; double-precision float (inexact)
number         ; supertype of integer and real
boolean        ; #t or #f
string         ; UTF-8 string
char           ; Unicode character
symbol         ; Interned symbol
null           ; Empty list / null value

;; Compound types (U₁)
(-> A B ... R)           ; Function type (last type is return)
(list T)                 ; Homogeneous list
(vector T)               ; Heterogeneous Scheme vector
(tensor T)               ; N-dimensional numeric tensor
(pair A B)               ; Cons pair
(* A B)                  ; Product type
(+ A B)                  ; Sum type (coproduct / either)

;; Polymorphic types
(forall (a b ...) T)     ; Universal quantification

;; Special types
any                      ; Top type (accepts anything)
nothing                  ; Bottom type (uninhabited)

;; Dependent types (ADR 0042)
(Pi ((x : A) ...) B)     ; Dependent function type: B may mention x
(Sigma ((x : A) ...) B)  ; Dependent pair type
(vector A n)             ; Length-indexed vector family
(F arg ...)              ; A define-type family applied to types and index terms
;; Index terms: integers, (+ m n), (- m n), (* m n), stable variables,
;; (car p), (cdr p), (vector-length v)

;; Type-level constructs (U₂ — erased at runtime)
(path A a b)             ; Identity/path type: proof that a ≡ b in A
(universe n)             ; Universe at level n
```

A `define-type` family declares the sort of each parameter that is not an ordinary type
argument: `(define-type (Matrix (a : (universe 0)) (m : integer) (n : integer)) (vector (vector a n) m))`.
`(Matrix real 2 3)` is expanded with its arguments when it is resolved, so it is the type
`(vector (vector real 3) 2)`. A standalone declaration `(: name type)` is the type the
following definition of `name` is checked against.

**Implementation:** Type expressions are parsed into `hott_type_expr_t` AST nodes ([eshkol.h](../../inc/eshkol/eshkol.h)) with kind tags (`hott_type_kind_t`) for each construct: `HOTT_TYPE_ARROW`, `HOTT_TYPE_LIST`, `HOTT_TYPE_FORALL`, `HOTT_TYPE_DEPENDENT` (Pi), `HOTT_TYPE_SIGMA`, `HOTT_TYPE_APP` (family application), `HOTT_TYPE_INDEX_LIT` and `HOTT_TYPE_INDEX_OP` (index terms), `HOTT_TYPE_PATH`, `HOTT_TYPE_UNIVERSE`, `HOTT_TYPE_SUM`, `HOTT_TYPE_PRODUCT`, etc. An annotation in the dependent language is resolved to a core term by `TypeChecker::resolveTerm`. Every other annotation resolves to the nominal type it always has.

### Definitional Equality

Two types are definitionally equal when their normal forms are the same term (`TypeEnvironment::areEquivalent`, ADR 0042). Normalisation unfolds a `let`-bound index variable to its value, expands `define-type` families with their arguments, and puts index arithmetic in polynomial normal form over the integers, which decides equality of polynomial index expressions. `(vector real (+ n 1))` and `(vector real (+ 1 n))` are one type, and `(vector real (+ m n))` at `m = 2`, `n = 3` is `(vector real 5)`. Terms are interned with binder names excluded, so alpha-equivalent types are one term.

---

## Bidirectional Type Checking

Eshkol's type checker operates in two complementary modes, following the bidirectional
type checking methodology (Pierce & Turner, 2000):

### Synthesis Mode

**Synthesis** (⇒) infers a type from the expression's structure (bottom-up). Used when the
type is determinable from the expression alone.

```
    ─────────────── (Syn-Int)        ─────────────────── (Syn-Bool)
    Γ ⊢ n ⇒ Integer                 Γ ⊢ #t ⇒ Boolean

    x:A ∈ Γ
    ────────────── (Syn-Var)
    Γ ⊢ x ⇒ A

    Γ ⊢ f ⇒ (→ A₁...Aₙ R)      Γ ⊢ aᵢ ⇐ Aᵢ  (for each i)
    ──────────────────────────────────────────────────────── (Syn-App)
                         Γ ⊢ (f a₁...aₙ) ⇒ R
```

Synthesis is used for: literals, variable references, function applications (when the
function's type is known), and arithmetic operations (via the numeric tower).

### Checking Mode

**Checking** (⇐) verifies that an expression matches an expected type (top-down). Used when
the expected type is known from context (e.g., function parameter types, explicit annotations).

```
    Γ, x:A ⊢ e ⇐ B
    ──────────────────────── (Chk-Lambda)
    Γ ⊢ (lambda (x) e) ⇐ (→ A B)

    Γ ⊢ c ⇒ Boolean    Γ ⊢ e₁ ⇐ B    Γ ⊢ e₂ ⇐ B
    ──────────────────────────────────────────── (Chk-If)
         Γ ⊢ (if c e₁ e₂) ⇐ B

    Γ ⊢ e ⇒ A      A ~ B
    ─────────────────────── (Chk-Subsumption)
         Γ ⊢ e ⇐ B
```

The subsumption rule uses **consistent subtyping** from gradual typing (see
[The Type Relation](#the-type-relation) below), not strict equality. This allows typed and
untyped code to interoperate seamlessly. Arguments, return annotations, branch results and
`the` ascriptions all go through the same judgment, so a type that fits in one position fits
in the others.

**How checking runs (ADR 0042).** Checking is synthesis followed by the tail rule. Synthesis records the precise type of every node. Each expression whose value becomes the value of the checked expression (each branch of `if`, `cond`, `case`, `when`, `unless`, the last expression of a body) is judged against the expected type at its own type. The join of two branches can be `Value`, which is consistent with anything. Judging the branches one by one finds the branch that does not fit and reports it there, with the expected type, the type found and the source span:

```scheme
(define (f (b : boolean)) : integer (if b 1 "no"))
;; [WARN] Type warning: result of 'f': expected Int64, got String (line 1:45)
```

Expected types come from a call's parameter types (`argument i of 'f'`), a parameter's function type against which a lambda argument is checked with its parameters at the domains and its body against the codomain (`result of the lambda in argument i of 'f'`), return annotations (`result of 'f'`), annotated `let` bindings (`binding 'x'`), `(: name type)` declarations (`definition of 'name'`), and `(the T e)` whose branches are judged by castability. Checking never changes the types written into the AST which code generation reads. A pass that binds variables at types synthesis did not see leaves the AST untouched and adds only new diagnostics.

### Constraint Generation and Unification

The type checker processes the AST in a single pass, generating constraints and solving them
via **unification**:

1. **Constraint generation**: Recursive AST traversal produces a set of type equality
   constraints `τ₁ = τ₂` and subtype constraints `τ₁ <: τ₂`.

2. **Unification**: Constraints are solved by finding a substitution σ mapping type
   variables to concrete types such that all constraints are satisfied.

3. **Subtype resolution**: Subtype constraints use the type hierarchy: `Integer <: Number`,
   `Number <: Value`, etc. The type environment caches subtype judgments in a
   `map<(sub_id, super_id), bool>` for O(1) amortised lookup.

4. **Error reporting**: When a judgment fails, the checker reports the expected type, the type found and the source location (and the span, when the reader measured one). Each diagnostic is also emitted as a structured Diagnostic v1 record (`E-TYPE`, `E-TYPE-DEPENDENT`). Severity follows the enforcement mode (see [Enforcement Modes](#enforcement-modes)).

**Implementation:** The `Context` class ([type_checker.cpp](../../lib/types/type_checker.cpp)) maintains a scope stack for lexical scoping. It also holds type aliases from `define-type` and tracks the current checking mode. Each AST node is processed by `TypeChecker::check` in checking mode or by `TypeChecker::synthesize` in synthesis mode.

### Which Forms Are Synthesized

The checker synthesises **every evaluated subexpression of every form it receives**
(since v1.3.5). A call is therefore checked against its callee's annotations wherever it is
written: inside a `cond` clause, a `do` step, a `guard` handler or a quasiquote escape
exactly as at top level.

| Group | Operations | What is synthesized |
|---|---|---|
| Sequencing and binding | `SEQUENCE`, `DEFINE`, `LET`, `LET*`, `LETREC`, `LETREC*`, `LAMBDA`, `SET` | every expression of a body, not only the last; every initialiser; the assigned value |
| Conditionals | `IF`, `COND`, `CASE`, `MATCH`, `WHEN`, `UNLESS`, `AND`, `OR` | tests, keys, the scrutinee, every branch body, every operand |
| Iteration | `DO`, named `let` | initialisers, steps, test, result and body |
| Control transfer | `GUARD`, `RAISE`, `CALL_CC`, `DYNAMIC_WIND` | body, handler clauses, the raised operand, the procedure and all three thunks |
| Multiple values | `VALUES`, `CALL_WITH_VALUES`, `LET_VALUES`, `LET_STAR_VALUES` | operands, producer, consumer and body |
| Quotation | `QUASIQUOTE`, `UNQUOTE`, `UNQUOTE_SPLICING` | escapes only, tracked by nesting level; quoted data is not evaluated |
| Ownership and regions | `WITH_REGION`, `BORROW`, `OWNED`, `MOVE`, `SHARED`, `WEAK_REF` | the body or operand |
| Calculus | `DERIVATIVE`, `GRADIENT`, `JACOBIAN`, `HESSIAN`, `DIVERGENCE`, `CURL`, `LAPLACIAN`, `DIRECTIONAL_DERIV`, `TAYLOR`, `DERIVATIVE_N` | the function, the point, the direction and the order |
| Calls and data | `CALL` (including a computed callee), `THE`, `TENSOR`, arithmetic with more than two operands, the logic, workspace and memory-machine primitives, `MAKE_PARAMETER` | the callee expression, every argument, every element |

Forms with no evaluated subexpression reach the checker as declarations or data (`QUOTE`,
`EXTERN`, `DEFINE_SYNTAX`, `DEFINE_TYPE`, `IMPORT`, `REQUIRE`, `PROVIDE`, ...), or never
reach it because the parser lowers them first: `case-lambda` to a lambda,
`define-record-type` to defines, `parameterize` to `let` plus `dynamic-wind`, `delay` to a
call on a lambda, `receive` and `define-values` to `call-with-values`. The expression of
`diff` is differentiated symbolically, not evaluated, and is left alone.

The typing rules for the multi-branch forms:

- **Scope.** Clause tests are expressions. Each branch body is checked in its own scope, so
  backward inference inside one branch cannot narrow an enclosing function's parameter.
  `cond`, `when` and the later operands of `and` see their test's predicate refinements, as
  `if` does. Linear-usage counters take the maximum over mutually exclusive branches.
- **Result.** The result is the join of the branch types, plus the value the form yields when
  no branch runs: `#f` for `cond`, `case`, `when` and `unless`. `match` raises and `guard`
  re-raises, so they add nothing. A branch that cannot be typed contributes `Value` and does
  not fail the form. `and` yields the join of `Boolean` with its last operand; `or` yields
  the join of its operands. `dynamic-wind` and `call-with-values` yield their thunk's or
  consumer's codomain; `with-region` and `borrow` yield their body's type.
- **Bound variables.** A `match` variable at the top of a pattern has the scrutinee's type. `(? pred name)` gives `name` the type a narrowing predicate proves. Variables inside cons, list and or patterns, a `guard` condition variable and `let-values` variables are `Value`.
- **Calculus operators.** An operator applied at a point yields `Value`; without a point it
  yields a function.

### Inferred Slots: Loop Parameters and Recursive Results

A named `let` binds a procedure whose parameters carry no annotation. Each parameter is an **inferred slot** whose type is the least common supertype of its seed and of every argument passed to it at a call that resolves to that loop's own binding (same scope index and bound type, so an inner binding that shadows the name does not count). The checker finds it by iterating to a fixpoint over the body:

1. Check the body with diagnostics held back.
2. If the pass widened a slot, roll back its diagnostics, recorded errors, linearity count
   and linear-usage counters, and check again.
3. The pass that widens nothing is the real check; its diagnostics are emitted.

A slot only moves strictly up its finite supertype chain, so the iteration terminates. The
`InferenceSlot` policy refuses a join that reaches `Value`: the slot keeps its type and the
offending argument is reported, as in `(loop "three")` for a slot seeded with `0`. The one
exception is a `Boolean` slot, because `#f` is Scheme's "nothing yet": a flag-or-value slot
widens to `Value`. Annotated and linear parameters are contracts and are never widened.

A `do` variable uses the `AdoptTop` policy: it is the fixpoint join of its initialiser and
its step, and adopts the join even at `Value`, because a step is an assignment and not an
argument check.

A recursive procedure's **result** is inferred the same way, as the least fixpoint over its
own calls: the first pass types a recursive call as `Never`, which a join ignores, and later
passes check against the inferred result. This covers a named `let` under `if` or `cond`, a
function `define`, an internal `define` and non-tail recursion.

---

## Gradual Typing Semantics

Eshkol implements **gradual typing** (Siek & Taha, 2006), where type annotations are
optional and, in the default mode, nominal type mismatches produce warnings rather than errors.
This design enables rapid prototyping with progressive type safety.

### Enforcement Modes

| Finding | `--types=gradual` (default) | `--types=strict` (`--strict-types`) | `--unsafe` |
|---|---|---|---|
| A failed dependent-type obligation: an index that is not definitionally equal to the one required, a universe inconsistency, an ill-formed Pi/Sigma/family type, a family or dependent call whose number of arguments is not its arity, assigning a variable an annotation uses as an index | error | error | not reported |
| A nominal type mismatch, including those the checking direction finds, and a vector index known statically to be outside a length known statically | warning | error | not reported |
| A linearity violation | error | error | not reported |
| An index not known statically at a typed boundary | accepted | accepted | accepted |

A dependent obligation is fatal in every mode but `--unsafe` because only a program that writes a dependent type can incur one. A rejected program writes no artefact on any engine. The bytecode VM asks the same front end before compiling (ADR 0042). A runtime check of an index that is not known statically is planned for v1.9.1, and the ladder that makes strict mode the default is in [ADR 0042](../design/adr/0042-dependent-type-enforcement.md).

### Consistency Relation

Two types `τ` and `σ` are **consistent** (written `τ ~ σ`) if and only if:

1. `τ = ?` (the unknown/dynamic type), or
2. `σ = ?`, or
3. `τ` and `σ` are structurally compatible:
   - Both are the same base type
   - Both are function types with pairwise consistent parameter and return types
   - Both are container types with consistent element types
   - `τ <: σ` in the type hierarchy (subtype consistency)

Consistency is **reflexive** and **symmetric** but **not transitive**. This is the key difference from subtyping that makes gradual typing work.

### The Type Relation

One module owns every judgment over types, `TypeRelation` ([type_relation.h](../../inc/eshkol/types/type_relation.h), [type_relation.cpp](../../lib/types/type_relation.cpp)), decided in [ADR 0013](../design/adr/0013-gradual-type-relation.md). It is a lightweight view over the interned types of one `TypeEnvironment`, and the checker constructs it wherever it needs a judgment. `TypeEnvironment` maintains small facades for static subtyping, join and printing that delegate to it and contain no rules of their own.

| Judgment | Meaning |
|---|---|
| `isSubtype(sub, super)` | Static subtyping. `Never` is bottom and `Value` is top. An unresolved type carries no evidence for a static judgment. |
| `isConsistent(a, b)` | Gradual consistency. `Value` and an unresolved type are consistent with every type. Function types are compared component by component. |
| `isConsistentSubtype(sub, super)` | The judgment used at arguments and return annotations: subtyping in which every dynamic component is acceptable. |
| `compatibility(from, to)` | The evidence for a flow: `Identity`, `Upcast` (static subtype, no runtime work), `Dynamic` (consistent only through `Value`: a checked cast), `Numeric` (both in the numeric tower) or `Incompatible`. `accepts` is everything but `Incompatible`. |
| `castable(actual, ascribed)` | The rule for `(the T expr)`: accepted whenever the two types can overlap. Callable types are mutually castable. |
| `join`, `joinAll`, `meet` | The lattice. Joins and meets recurse through unions, pairs and function types, then use the nominal graph. `Never` is the join identity; disjoint concrete types meet at `Never`. |
| `narrow(current, proven)` | Occurrence typing: the type of a variable inside a branch guarded by a predicate. |
| `widen(slot, incoming, policy)` | How an inferred slot absorbs an incoming type, under the `InferenceSlot` or `AdoptTop` policy described above. |
| `pairProjection(pair, side)` | The type of `car` or `cdr` of a pair type. `cdr` of a value not known to be a pair is `Value`. |
| `print(type)` | The spelling used in every diagnostic. |

Structural rules:

- **Function types** are contravariant in their parameters and covariant in their result.
  `(-> Int64 Number)` does not fit `(-> Number Number)`; `(-> Number Int64)` does. A
  different number of parameters never fits. A dynamic parameter or result stays acceptable
  inside a signature, so an unannotated lambda fits any function type of its arity.
  `Function` (the annotation `procedure`) is the top of the function types.
- **Pair components** are covariant. A fully dynamic pair prints as `Pair`; a tracked one as
  `Pair<A, B>`.
- **Unions.** A type fits a union if it fits one arm; a union fits a target if every arm does.
- **Branches.** Every branch-producing form uses the same `join`, so `if` and the equivalent
  `cond` have the same type. Branches with no more specific representable common type
  produce `Value`.

Diagnostics use the relation printer, so a function signature prints as its arrow (`(-> Number Int64)`, `(-> String ... Value)` for a variadic procedure) and the generic procedure type prints as `Function`. The user-facing account of these rules, which includes runnable examples, is [the gradual typing guide](../guide/GRADUAL_TYPING.md).

### Cast Insertion

At type boundaries where typed code meets untyped code, the compiler conceptually inserts **runtime casts**. In Eshkol, these casts are trivially satisfied by the tagged value system, as every value already carries its type tag at runtime, which means casting is simply a runtime type check.

```scheme
;; Typed function
(define (square (x : real)) : real
  (* x x))

;; Untyped call — compiler inserts implicit cast (real? check at runtime)
(define y (square some-untyped-value))
```

### Practical Implications

- **All Scheme code compiles**: untyped programs have type `?` everywhere, and `? ~ τ` for
  all `τ`, so no type errors are possible.
- **Type annotations are optimisation hints**: when the compiler knows a value is `Int64`,
  it can emit direct machine instructions instead of polymorphic dispatch.
- **Progressive typing**: developers can add annotations incrementally, each one providing
  more compile-time safety and better performance.
- **Warnings guide improvement**: type warnings identify potential errors without blocking
  development.

---

## Numeric Type Hierarchy

### Scheme Numeric Tower

Eshkol implements the R7RS numeric tower with exact/inexact distinction:

```
                    Number
                   /      \
              Exact        Inexact
             /    \            \
         Integer  Rational    Real (Float64)
        /     \                     \
    Int64   BigInt               Complex
```

| Type | Exactness | Representation | Range |
|------|-----------|----------------|-------|
| Int64 | Exact | 64-bit signed | -2^63 to 2^63 - 1 |
| BigInt | Exact | Limb array (arbitrary) | Unbounded |
| Rational | Exact | Numerator/denominator (always reduced) | Exact fractions |
| Float64 | Inexact | IEEE 754 double | ~15 decimal digits |
| Complex | Inexact | `{real: f64, imag: f64}` | Complex plane |

### Arithmetic Promotion Rules

When operands have different numeric types, the compiler promotes according to R7RS semantics:

| Left | Right | Result | Rule |
|------|-------|--------|------|
| Int64 | Int64 | Int64 | Same type |
| Int64 | Float64 | Float64 | Exact + inexact = inexact |
| Int64 | BigInt | BigInt | Promote to wider exact |
| BigInt | Float64 | Float64 | Exact + inexact = inexact |
| BigInt | Rational | Rational | Both exact, rational is more general |
| Any numeric | Complex | Complex | Complex absorbs all |
| Int64 overflow | — | BigInt | Automatic promotion |
| BigInt fits int64 | — | Int64 | Automatic demotion |

**Implementation:** The `promoteForArithmetic` method in the type environment walks the
supertype chains of both operands to find the least common supertype. The result is cached
for performance.

---

## Ownership and Linearity

### Linear Types

Eshkol supports **linear types** for resource management. A linear value must be used **exactly once** and cannot be duplicated or silently discarded.

```
    Γ, x:!A ⊢ e : B      x used exactly once in e
    ──────────────────────────────────────────────── (Linear-Intro)
              Γ ⊢ (lambda (x) e) : !A → B
```

The `LinearContext` class tracks usage counts for linear variables:
- `Unused`: declared but not yet consumed
- `UsedOnce`: consumed exactly once (valid)
- `UsedMultiple`: consumed more than once (error: duplication)

Linear types are used for:
- File handles (must be closed)
- Mutable references (single-owner mutation)
- Arena-allocated objects (tracked lifetime)

### Borrow Checking

The `BorrowChecker` enforces Rust-inspired ownership rules:

| State | Can Move? | Can Borrow Shared? | Can Borrow Mutable? |
|-------|-----------|--------------------|---------------------|
| `Owned` | Yes | Yes | Yes |
| `Moved` | No | No | No |
| `BorrowedShared` | No | Yes (multiple) | No |
| `BorrowedMut` | No | No | No (exclusive) |
| `Dropped` | No | No | No |

**Rules enforced:**
1. A value can be moved at most once
2. While borrowed, the value cannot be moved
3. Mutable borrows are exclusive (no concurrent borrows)
4. Shared borrows allow multiple simultaneous readers
5. Borrows must not outlive the borrowed value

An `UnsafeContext` provides an escape hatch for FFI and low-level memory operations,
bypassing linear type and borrow checking within explicitly marked unsafe blocks.

---

## Dependent Dimension Tracking

The dependent type layer tracks **compile-time values** (CTValues) that flow through tensor operations. This arrangement supports static verification of dimension constraints.

```cpp
// CTValue can be:
// - Literal natural: CTValue::makeNat(100)
// - Boolean: CTValue::makeBool(true)
// - Symbolic expression: CTValue::makeExpr(ast_ptr)
// - Unknown: CTValue::makeUnknown()
```

**Dimension checking rules** (from [dependent.cpp](../../lib/types/dependent.cpp)):

| Operation | Constraint | Error if violated |
|-----------|-----------|-------------------|
| `(vref v i)` | `0 <= i < length(v)` | Index out of bounds |
| `(matmul A B)` | `cols(A) = rows(B)` | Dimension mismatch |
| `(tensor-dot a b)` | `length(a) = length(b)` | Vector length mismatch |
| `(reshape v dims)` | `product(dims) = length(v)` | Element count mismatch |

When dimensions are known at compile time, the `DimensionChecker` verifies constraints
statically. When dimensions are unknown (runtime-determined), checks are deferred to runtime.

**Example:**

```scheme
(define (safe-matmul (A : (tensor real)) (B : (tensor real)))
  ;; Compiler tracks: A is m×n, B is n×p → result is m×p
  ;; If A is 3×4 and B is 5×2, compile-time warning:
  ;; "matmul dimension mismatch: inner dimensions 4 ≠ 5"
  (matmul A B))
```

---

## Type Annotations

Eshkol supports several annotation forms:

**Inline parameter types:**

```scheme
(define (add-ints (x : integer) (y : integer)) : integer
  (+ x y))
```

**Separate type declarations:**

```scheme
(: factorial (-> integer integer))
(define (factorial n)
  (if (<= n 1) 1 (* n (factorial (- n 1)))))
```

**Lambda type annotations:**

```scheme
(lambda ((x : real)) : real
  (* x x))
```

**Type aliases:**

```scheme
(define-type Point (pair real real))
(define-type Matrix (tensor real))
(define-type Predicate (-> any boolean))
```

**Parameterised type aliases:**

```scheme
(define-type (Maybe a) (+ a null))
(define-type (Either a b) (+ a b))
```

---

## Implementation Details

### Subtype Caching

The type environment caches subtype judgments for O(1) amortised lookup:

```cpp
mutable map<pair<uint16_t, uint16_t>, bool> subtype_cache_;
mutable map<uint16_t, PiType> function_type_cache_;
mutable map<uint16_t, pair<TypeId, TypeId>> pair_element_cache_;
mutable map<uint16_t, vector<CTValueSimple>> dimension_cache_;
```

### Type ID Allocation

| ID Range | Purpose |
|----------|---------|
| 0-9 | Reserved (universes, special) |
| 10-99 | Ground types (Integer, Real, Boolean, etc.) |
| 100-199 | Collection types (List, Vector, Tensor, etc.) |
| 200-299 | Proposition types (Eq, LessThan, etc.) |
| 300-499 | Dynamically allocated pair types |
| 500-999 | Dynamically allocated function types |
| 1000+ | User-defined types |

### Runtime Representation Mapping

Each compile-time type maps to a runtime representation for codegen:

| RuntimeRep | Description | Used by |
|------------|-------------|---------|
| `Int64` | 64-bit signed integer | Integer, Natural, Boolean, Char |
| `Float64` | IEEE 754 double | Real, Float64 |
| `Pointer` | Pointer to heap object | String, List, Vector, Tensor |
| `TaggedValue` | Full 16-byte tagged value | Polymorphic contexts |
| `Struct` | LLVM struct type | Closures, dependent pairs |
| `Erased` | No runtime representation | Propositions, universe types |

---

## v1.1 Type Extensions

Eshkol v1.1 ("accelerate") extends the core type system with five categories of new types: logic variables for symbolic reasoning, consciousness engine heap subtypes for active inference, exact arithmetic types for R7RS compliance, port type flag encoding for I/O, and promises for lazy evaluation.

All v1.1 types follow the same architectural pattern established in v1.0: immediate values occupy a single `eshkol_tagged_value_t` (16 bytes), while heap-allocated types use `ESHKOL_VALUE_HEAP_PTR` (type tag 8) with an `eshkol_object_header_t` prefix (8 bytes) that carries the subtype discriminator.

### 1. Logic Variable Type (ESHKOL_VALUE_LOGIC_VAR)

Logic variables are the only new *immediate* type added in v1.1. They occupy type tag `10` in the `eshkol_value_type_t` enum, placed directly after the consolidated pointer types (8-9) and before the reserved multimedia range (16-19).

**Tagged value encoding:**

| Field      | Type     | Value                          |
|------------|----------|--------------------------------|
| `type`     | `uint8_t`  | `10` (`ESHKOL_VALUE_LOGIC_VAR`) |
| `flags`    | `uint8_t`  | `0`                            |
| `reserved` | `uint16_t` | `0`                            |
| `data.int_val` | `int64_t` | Variable ID (monotonic, 0-based) |

**Parser integration.** The parser recognises the `?x` syntax (where `?` is followed by one or more identifier characters) as a logic variable. This is R7RS-compatible because `?` is a valid identifier-start character in Scheme. When the lexer produces a `TOKEN_SYMBOL` whose value begins with `?` and has length > 1, the parser sets the AST node type to `ESHKOL_OP` with operation `ESHKOL_LOGIC_VAR_OP`. It calls `eshkol_make_logic_var(name)` to obtain the variable ID, which is stored in `ast.operation.logic_var_op.var_id`. The variable name string is also copied into the AST node for display purposes.

**Variable ID allocation.** The global variable registry in `logic.cpp` maintains:
- `g_var_names[LOGIC_VAR_MAX]` -- static array of interned name pointers (max 65,536 variables)
- `g_var_count` -- `std::atomic<uint64_t>` counter for ID allocation
- `g_var_mutex` -- `std::mutex` protecting the name array

`eshkol_make_logic_var(name)` acquires the mutex, performs a linear scan of `g_var_names` to check for an existing registration (same name always returns the same ID), and if not found, atomically increments `g_var_count` via `fetch_add(1)` to allocate a new slot. Name strings are interned in a separate `g_var_name_pool` (lock-free atomic offset bump allocator) to avoid per-variable heap allocation. The mutex serialises the compound find-then-register operation, while the atomic counter provides the unique ID guarantee even under concurrent registration attempts that race past the limit check.

**Unification semantics.** The `eshkol_unify()` function implements Robinson's unification algorithm with occurs check:

1. **Walk** both terms through the substitution to resolve variable chains.
2. If the walked terms are **identical** (same type and value, including same logic variable ID), return the substitution unchanged.
3. If either walked term is a **logic variable**, perform the **occurs check** (recursive descent into fact arguments with a depth limit of 1,000) to prevent circular bindings, then return an extended substitution binding that variable to the other term.
4. If both walked terms are **HEAP_PTR** values with **HEAP_SUBTYPE_FACT** headers, perform **structural unification**: check predicate pointer equality (interned symbols), check arity equality, then recursively unify each argument pair.
5. Otherwise, unification **fails** (returns `NULL`).

Access macros for type checking:
```c
#define ESHKOL_IS_LOGIC_VAR(tv)  ((tv).type == ESHKOL_VALUE_LOGIC_VAR)
#define ESHKOL_LOGIC_VAR_ID(tv)  ((tv).data.int_val)
```

### 2. Consciousness Engine Heap Subtypes

The consciousness engine introduces five new heap subtypes (12, 13, 15, 16, 17) under the existing `ESHKOL_VALUE_HEAP_PTR` type tag. Subtype 14 is reserved for rules (planned for v1.2 backward chaining). All consciousness engine objects are arena-allocated with the standard `eshkol_object_header_t` prefix.

#### HEAP_SUBTYPE_SUBSTITUTION (12)

Substitutions are immutable mappings from logic variable IDs to terms, used by the unification engine. They follow **copy-on-extend semantics**: each `eshkol_extend_subst()` call allocates a new substitution containing all old bindings plus the new one. The old substitution is never modified (arena-allocated, never freed), which enables backtracking by simply discarding the extended substitution.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_substitution_t][var_ids...][terms...]`

**Struct definition** (`inc/eshkol/core/logic.h`):

```c
typedef struct eshkol_substitution {
    uint32_t num_bindings;   // Current number of bound variables
    uint32_t capacity;       // Allocated capacity for parallel arrays
    /* Followed by: uint64_t var_ids[capacity] */
    /* Followed by: eshkol_tagged_value_t terms[capacity] */
} eshkol_substitution_t;
```

| Field           | Type       | Size   | Description                              |
|-----------------|------------|--------|------------------------------------------|
| `num_bindings`  | `uint32_t` | 4 bytes | Number of active bindings                |
| `capacity`      | `uint32_t` | 4 bytes | Array capacity (grows on extend)         |
| `var_ids[]`     | `uint64_t[]` | 8 * capacity bytes | Variable ID parallel array |
| `terms[]`       | `eshkol_tagged_value_t[]` | 16 * capacity bytes | Bound term parallel array |

Total allocation: `8 (header) + 8 (struct) + capacity * (8 + 16)` bytes.

Lookup is linear scan over the `var_ids` array (sufficient for v1.1 workloads). Access macros:
```c
#define SUBST_VAR_IDS(s) ((uint64_t*)((uint8_t*)(s) + sizeof(eshkol_substitution_t)))
#define SUBST_TERMS(s)   ((eshkol_tagged_value_t*)((uint8_t*)(s) + sizeof(eshkol_substitution_t) + (s)->capacity * sizeof(uint64_t)))
```

#### HEAP_SUBTYPE_FACT (13)

Facts represent predicate-argument structures of the form `(predicate arg1 arg2 ...)`. The predicate is stored as a pointer to an interned symbol (`HEAP_SUBTYPE_SYMBOL`), which supports O(1) predicate matching via pointer equality.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_fact_t][args...]`

**Struct definition** (`inc/eshkol/core/logic.h`):

```c
typedef struct eshkol_fact {
    uint64_t predicate;    // Pointer to interned symbol (HEAP_SUBTYPE_SYMBOL)
    uint32_t arity;        // Number of arguments
    uint32_t _pad;         // Padding for alignment
    /* Followed by: eshkol_tagged_value_t args[arity] */
} eshkol_fact_t;
```

| Field        | Type       | Size   | Description                              |
|--------------|------------|--------|------------------------------------------|
| `predicate`  | `uint64_t` | 8 bytes | Interned symbol pointer                 |
| `arity`      | `uint32_t` | 4 bytes | Number of arguments                     |
| `_pad`       | `uint32_t` | 4 bytes | Alignment padding                       |
| `args[]`     | `eshkol_tagged_value_t[]` | 16 * arity bytes | Argument values |

Total allocation: `8 (header) + 16 (struct) + arity * 16` bytes.

Access macro:
```c
#define FACT_ARGS(f) ((eshkol_tagged_value_t*)((uint8_t*)(f) + sizeof(eshkol_fact_t)))
```

#### HEAP_SUBTYPE_KNOWLEDGE_BASE (15)

The knowledge base is a growable collection of fact pointers with query support. It uses arena allocation. When the facts array is full, a new larger array is allocated and the old pointers are copied. An optional arena-allocated predicate hash index (`pred_index`) is populated once `num_facts` reaches the index threshold.

**Memory layout:** `[eshkol_object_header_t][eshkol_knowledge_base_t]`

**Struct definition** (`inc/eshkol/core/logic.h`):

```c
typedef struct eshkol_knowledge_base {
    uint32_t num_facts;              // Number of asserted facts
    uint32_t capacity;               // Array capacity
    eshkol_fact_t** facts;           // Arena-allocated array of fact pointers
    void* pred_index;                // Optional arena-allocated predicate index (NULL when small/evacuated)
} eshkol_knowledge_base_t;
```

| Field        | Type              | Size    | Description                              |
|--------------|-------------------|---------|------------------------------------------|
| `num_facts`  | `uint32_t`        | 4 bytes | Current fact count                       |
| `capacity`   | `uint32_t`        | 4 bytes | Allocated array slots                    |
| `facts`      | `eshkol_fact_t**` | 8 bytes | Pointer to arena-allocated fact pointer array |
| `pred_index` | `void*`           | 8 bytes | Optional arena-allocated predicate hash index |

Total struct size: 24 bytes (plus object header). The facts array itself is a separately arena-allocated block of `capacity * 8` bytes.

Query (`eshkol_kb_query`) returns a cons list of substitutions by attempting unification of the query pattern against each fact in the knowledge base. An optional initial substitution may be provided to constrain the query.

#### HEAP_SUBTYPE_FACTOR_GRAPH (16)

Factor graphs support probabilistic inference via the sum-product algorithm (loopy belief propagation) in log-space. Variables are discrete random variables, factors connect variable subsets via conditional probability tables (CPTs), and beliefs are maintained as log-probability vectors.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_factor_graph_t]`

**Factor struct** (`inc/eshkol/core/inference.h`):

```c
typedef struct eshkol_factor {
    uint32_t num_vars;         // Number of connected variables
    uint32_t cpt_size;         // Total entries in CPT (product of connected variable dims)
    double*  cpt;              // Pointer to log-probability tensor (arena-allocated)
    uint32_t* dims;            // Dimension of each connected variable's state space
    /* Followed by: uint32_t var_indices[num_vars] */
} eshkol_factor_t;
```

| Field        | Type         | Size    | Description                              |
|--------------|--------------|---------|------------------------------------------|
| `num_vars`   | `uint32_t`   | 4 bytes  | Number of variables this factor connects |
| `cpt_size`   | `uint32_t`   | 4 bytes  | Flat CPT array length (d0 * d1 * ... * dn) |
| `cpt`        | `double*`    | 8 bytes  | Log-probability tensor data              |
| `dims`       | `uint32_t*`  | 8 bytes  | Per-variable state space dimensions      |
| `var_indices[]` | `uint32_t[]` | 4 * num_vars bytes | Indices into factor graph's variable array |

**Factor graph struct** (`inc/eshkol/core/inference.h`):

```c
typedef struct eshkol_factor_graph {
    uint32_t num_vars;         // Total number of random variables
    uint32_t num_factors;      // Number of factors currently added
    uint32_t max_factors;      // Capacity of factors array
    uint32_t _pad;             // Padding for alignment
    double** beliefs;          // beliefs[i] = log-probability vector for variable i
    uint32_t* var_dims;        // var_dims[i] = number of states for variable i
    eshkol_factor_t** factors; // Array of factor pointers
    double** msg_fv;           // Messages from factors to variables
    double** msg_vf;           // Messages from variables to factors
    uint32_t total_messages;   // Total number of factor-variable edges
} eshkol_factor_graph_t;
```

| Field             | Type                | Size    | Description                              |
|-------------------|---------------------|---------|------------------------------------------|
| `num_vars`        | `uint32_t`          | 4 bytes  | Variable count                          |
| `num_factors`     | `uint32_t`          | 4 bytes  | Current factor count                    |
| `max_factors`     | `uint32_t`          | 4 bytes  | Factor array capacity                   |
| `_pad`            | `uint32_t`          | 4 bytes  | Alignment padding                       |
| `beliefs`         | `double**`          | 8 bytes  | Array of per-variable belief vectors    |
| `var_dims`        | `uint32_t*`         | 8 bytes  | State space dimension per variable      |
| `factors`         | `eshkol_factor_t**` | 8 bytes  | Factor pointer array                    |
| `msg_fv`          | `double**`          | 8 bytes  | Factor-to-variable message arrays       |
| `msg_vf`          | `double**`          | 8 bytes  | Variable-to-factor message arrays       |
| `total_messages`  | `uint32_t`          | 4 bytes  | Edge count (for message array sizing)   |

Total struct size: 60 bytes (with 4 bytes trailing padding to 64 for alignment, plus 8-byte header).

Beliefs are initialised to uniform (`log(1/dim)`) on construction. The `eshkol_fg_infer()` function performs loopy BP with configurable iteration limit and convergence tolerance. `fg-update-cpt!` enables learning by mutating a factor's CPT and resetting all messages, causing beliefs to reconverge on the next inference pass.

Free energy computation follows the variational formulation: `F = E_q[ln q(s)] - E_q[ln p(o,s)]`. Observations are passed as `#(var_index observed_state)` pairs, not full state vectors. Expected free energy decomposes into pragmatic value, which is goal achievement, and epistemic value, which is uncertainty reduction.

#### HEAP_SUBTYPE_WORKSPACE (17)

The global workspace implements Global Workspace Theory (Baars 1988, Bengio 2017). Cognitive modules, which are Eshkol closures, compete for attention by using softmax over salience scores. The proposal from the winning module becomes the new content of the workspace, broadcast to all modules in the next cycle.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_workspace_t][modules...]`

**Module struct** (`inc/eshkol/core/workspace.h`):

```c
typedef struct eshkol_workspace_module {
    char* name;                        // Module name (arena-allocated string)
    eshkol_tagged_value_t process_fn;  // Closure tagged value
    double salience;                   // Last computed salience score
} eshkol_workspace_module_t;
```

| Field        | Type                      | Size     | Description                              |
|--------------|---------------------------|----------|------------------------------------------|
| `name`       | `char*`                   | 8 bytes   | Arena-allocated name string             |
| `process_fn` | `eshkol_tagged_value_t`   | 16 bytes  | Closure: `(tensor -> (cons double tensor))` |
| `salience`   | `double`                  | 8 bytes   | Last salience score from competition    |

Module struct size: 32 bytes.

**Workspace struct** (`inc/eshkol/core/workspace.h`):

```c
typedef struct eshkol_workspace {
    uint32_t num_modules;              // Current registered module count
    uint32_t max_modules;              // Module array capacity
    uint32_t dim;                      // Workspace vector dimension
    uint32_t step_count;               // Cognitive cycle counter
    double* content;                   // Current workspace content (arena tensor data)
    /* Followed by: eshkol_workspace_module_t modules[max_modules] */
} eshkol_workspace_t;
```

| Field         | Type       | Size    | Description                              |
|---------------|------------|---------|------------------------------------------|
| `num_modules` | `uint32_t` | 4 bytes  | Registered module count                 |
| `max_modules` | `uint32_t` | 4 bytes  | Module array capacity                   |
| `dim`         | `uint32_t` | 4 bytes  | Content vector dimension                |
| `step_count`  | `uint32_t` | 4 bytes  | Cycles completed                        |
| `content`     | `double*`  | 8 bytes  | Pointer to workspace content doubles    |

Total struct size: 24 bytes (plus 8-byte header, plus `max_modules * 32` bytes for the trailing module array).

The `ws-step!` cognitive cycle is implemented in LLVM codegen (not the C runtime) because it must invoke Eshkol closures via `codegenClosureCall`. C runtime helpers `eshkol_ws_make_content_tensor` (wraps content doubles into a tensor tagged value for passing to closures) and `eshkol_ws_step_finalize` (performs softmax over salience scores, copies winner's proposal to workspace content) handle the non-closure parts.

Access macro:
```c
#define WS_MODULES(ws) ((eshkol_workspace_module_t*)((uint8_t*)(ws) + sizeof(eshkol_workspace_t)))
```

### 3. Exact Arithmetic Types

#### Bignum (HEAP_SUBTYPE_BIGNUM = 11)

Bignums provide arbitrary-precision exact integers as required by R7RS. They use a sign-magnitude representation with an array of 64-bit "limbs" stored little-endian (least significant limb first).

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_bignum_t][limbs...]`

**Struct definition** (`inc/eshkol/core/bignum.h`):

```c
typedef struct eshkol_bignum {
    int32_t  sign;       // 0 = non-negative, 1 = negative
    uint32_t num_limbs;  // Number of 64-bit limbs
    /* uint64_t limbs[] follows in memory */
} eshkol_bignum_t;
```

| Field       | Type       | Size   | Description                              |
|-------------|------------|--------|------------------------------------------|
| `sign`      | `int32_t`  | 4 bytes | 0 = non-negative, 1 = negative          |
| `num_limbs` | `uint32_t` | 4 bytes | Limb count                              |
| `limbs[]`   | `uint64_t[]` | 8 * num_limbs bytes | Little-endian limb array |

The numeric value is: `sign_factor * sum(limbs[i] * 2^(64*i), i=0..num_limbs-1)`, where `sign_factor` is 1 if `sign == 0`, and -1 if `sign == 1`. Zero is represented as `num_limbs=1, limbs[0]=0, sign=0`.

**`__uint128_t` arithmetic.** The implementation uses GCC/Clang's 128-bit integer extension (`__uint128_t`) extensively for carry propagation in the core algorithms:
- **Addition**: `__uint128_t sum = (__uint128_t)av + (__uint128_t)bv + carry` -- the upper 64 bits become the next carry.
- **Multiplication**: `__uint128_t prod = (__uint128_t)a[i] * (__uint128_t)b_limb + (__uint128_t)result[i + offset] + carry` -- schoolbook multiply with 128-bit intermediate.
- **Division**: Knuth's Algorithm D with 128-bit trial quotient estimation (`(__uint128_t)un[j+n] << 64 | un[j+n-1]`).
- **String conversion**: repeated division by 10 with 128-bit remainder accumulation.

Bignums are immutable (arena-allocated). All arithmetic operations return new bignums. The tagged value stores the data pointer (after the 8-byte header) with type tag `ESHKOL_VALUE_HEAP_PTR` (8). Detection uses the header subtype:

```c
#define ESHKOL_IS_BIGNUM(val) \
    ((val).type == ESHKOL_VALUE_HEAP_PTR && \
     (val).data.ptr_val != 0 && \
     ESHKOL_GET_SUBTYPE((void*)(val).data.ptr_val) == HEAP_SUBTYPE_BIGNUM)
```

Codegen dispatch uses runtime functions (`eshkol_bignum_binary_tagged`, `eshkol_bignum_compare_tagged`, `eshkol_is_bignum_tagged`) via the alloca/store/call/load pattern. Operation codes for `eshkol_bignum_binary_tagged`: 0=add, 1=sub, 2=mul, 3=div, 4=mod, 5=quotient, 6=remainder, 7=neg. Exponentiation (`eshkol_bignum_pow`) uses repeated squaring for O(log n) multiplications. Bitwise operations follow R7RS two's complement semantics for negative bignums.

**Overflow promotion.** When int64 arithmetic overflows, `eshkol_bignum_from_overflow(arena, a, b, op)` computes the correct bignum result. The codegen detects overflow via LLVM intrinsics (e.g., `llvm.sadd.with.overflow.i64`) and branches to bignum promotion.

#### Rational (HEAP_SUBTYPE_RATIONAL = 19)

Rationals provide exact rational numbers as R7RS `numerator/denominator` pairs. They are always stored in reduced form with a positive denominator.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][eshkol_rational_t]`

**Struct definition** (`inc/eshkol/core/rational.h`):

```c
typedef struct {
    int64_t numerator;
    int64_t denominator;
} eshkol_rational_t;
```

| Field         | Type      | Size   | Description                              |
|---------------|-----------|--------|------------------------------------------|
| `numerator`   | `int64_t` | 8 bytes | Numerator (may be negative)             |
| `denominator` | `int64_t` | 8 bytes | Denominator (always > 0)                |

Total allocation: `8 (header) + 16 (struct) = 24` bytes.

**GCD reduction invariant.** Every `eshkol_rational_create()` call normalises the result:
1. If `denominator == 0`, fall back to `0/1`.
2. If `denominator < 0`, negate both numerator and denominator.
3. Compute `g = gcd(|numerator|, denominator)` and divide both by `g`.

Arithmetic operations (`add`, `sub`, `mul`, `div`) use 128-bit intermediate arithmetic (`__int128_t`) to avoid overflow during cross-multiplication, with a corresponding `gcd128()` for safe reduction. If the result does not fit in `int64_t` after GCD reduction, the operation falls back to double-precision floating-point.

**R7RS exactness rule.** The tagged dispatch function `eshkol_rational_binary_tagged` returns an exact rational if both operands are exact, and an inexact double if either operand is inexact. Mixed int/rational operands are handled by promoting the integer to rational form (`n/1`).

Rounding operations (`floor`, `ceil`, `truncate`, `round`) return exact `int64_t` results. The `rationalize` function implements R7RS `(rationalize x epsilon)` to find the simplest rational within epsilon of x.

### 4. Port Type Flag Encoding

Port types deviate from the standard type tag model. Rather than using a dedicated type tag value or a heap subtype, ports encode their directionality as **flag bits OR'd into the type byte** alongside `ESHKOL_VALUE_HEAP_PTR` (8).

**Flag definitions** (`inc/eshkol/eshkol.h`):

```c
#define ESHKOL_PORT_INPUT_FLAG    0x10   // Input port
#define ESHKOL_PORT_OUTPUT_FLAG   0x40   // Output port
#define ESHKOL_PORT_BINARY_FLAG   0x04   // Binary port (vs textual)
#define ESHKOL_PORT_ANY_FLAG      0x50   // Mask: input (0x10) | output (0x40)
```

**Type byte values:**

| Port Kind              | Type Byte Value                            | Hex  |
|------------------------|--------------------------------------------|------|
| Input port             | `ESHKOL_VALUE_HEAP_PTR \| ESHKOL_PORT_INPUT_FLAG`  | `0x18` |
| Output port            | `ESHKOL_VALUE_HEAP_PTR \| ESHKOL_PORT_OUTPUT_FLAG` | `0x48` |
| Input binary port      | `ESHKOL_VALUE_HEAP_PTR \| 0x10 \| 0x04`            | `0x1C` |
| Output binary port     | `ESHKOL_VALUE_HEAP_PTR \| 0x40 \| 0x04`            | `0x4C` |
| Input-output port      | `ESHKOL_VALUE_HEAP_PTR \| 0x10 \| 0x40`            | `0x58` |

**Detection pattern.** Because the type byte is not a simple equality check, port detection must use bitwise AND:

```c
// CORRECT: detect any port (input or output)
bool is_port = (type_tag & ESHKOL_PORT_ANY_FLAG) != 0;

// INCORRECT: this always returns false for ports
bool is_port = (type_tag == ESHKOL_VALUE_HEAP_PTR);  // WRONG
```

This encoding was the root cause of a hanging-stdin failure mode in `readChar`/`peekChar`: the old code checked `type_tag == ESHKOL_VALUE_HEAP_PTR` (0x08), which never matched a port type byte like `0x18`, causing the fallback to stdin. The correct check is `AND(type_tag, 0x50) != 0`.

The heap object retains `HEAP_SUBTYPE_PORT` (9) within its `eshkol_object_header_t`, so subtype-based dispatch (for example, in the display system) operates as normal. The flag-bit encoding is specific to the *tagged value's type byte* and exists to enable fast port-direction checks without dereferencing the heap pointer.

### 5. Promise Type (HEAP_SUBTYPE_PROMISE = 18)

Promises implement R7RS `delay`/`force` with memoisation. The parser desugars `(delay expr)` into a call to `%make-lazy-promise` with a thunk `(lambda () expr)` as its argument.

**Memory layout:** `[eshkol_object_header_t (8 bytes)][forced (8 bytes)][thunk (16 bytes)][cached (16 bytes)]`

| Offset | Field    | Type                     | Size     | Description                              |
|--------|----------|--------------------------|----------|------------------------------------------|
| 0      | `forced` | `int64_t`                | 8 bytes  | 0 = not yet forced, 1 = already forced  |
| 8      | `thunk`  | `eshkol_tagged_value_t`  | 16 bytes | Closure to evaluate on first force      |
| 24     | `cached` | `eshkol_tagged_value_t`  | 16 bytes | Memoized result (valid when forced = 1) |

Total allocation: `8 (header) + 40 (data) = 48` bytes.

Note that unlike the other consciousness engine types, the promise does not have a named C struct. Its layout is defined implicitly by the LLVM codegen in `llvm_codegen.cpp`, which uses GEP (GetElementPtr) with byte offsets to access the three fields.

**Force semantics.** When `(force promise)` is called:
1. Check that the value is `ESHKOL_VALUE_HEAP_PTR` with `HEAP_SUBTYPE_PROMISE` header.
2. Load the `forced` flag at offset 0.
3. If `forced != 0`: return the `cached` value at offset 24.
4. If `forced == 0`: invoke the thunk closure at offset 8, store the result into `cached` at offset 24, set `forced = 1`, and return the result.
5. If the argument is not a promise, return it as-is (R7RS: `force` on a non-promise is identity).

`(make-promise val)` creates an already-forced promise (`forced = 1`, `cached = val`), used for wrapping concrete values in the promise protocol.

---

## Implementation Source Files

The type system is implemented across several files:

| File | Purpose |
|------|---------|
| `inc/eshkol/types/hott_types.h` | HoTT foundation: universe levels (U0-UOmega), type flags (exact, linear, proof), supertype hierarchy, subtype checking with caching, type promotion rules |
| `lib/types/hott_types.cpp` | HoTT type system implementation |
| `inc/eshkol/types/dependent.h` | Dependent type support: CTValue (compile-time values for array dimensions, type-level naturals, booleans, symbolic expressions), DependentType for types parameterized by compile-time values |
| `lib/types/dependent.cpp` | Dependent type checking implementation (Phase 5 of HoTT) |
| `inc/eshkol/types/type_checker.h` | Bidirectional type checker interface |
| `lib/types/type_checker.cpp` | Type checker implementation: synthesis mode, checking mode, synthesis of every control form, inferred-slot fixpoints, constraint generation, unification |
| `inc/eshkol/types/type_relation.h` | The gradual type relation: subtyping, consistency, consistent subtyping, flow evidence, casts, join and meet, narrowing, slot widening, pair projection, printing |
| `lib/types/type_relation.cpp` | Type relation implementation |
| `tests/types/type_relation_test.cpp` | Direct contract for the relation: arrow variance, dynamic components, disjoint joins and meets, pair covariance, printing, both widening policies |
| `tests/typesystem/` | Scheme fixtures in accept/reject pairs for every control form, branch joins, return annotations, arrow subtyping, loop-parameter widening and recursive results (`scripts/run_typesystem_tests.sh`) |

### Key Type System Concepts in Code

**Universe levels** (`hott_types.h`): The type hierarchy is organised into four universe levels:

- `U0`: Ground types: integer, float64, string, char, boolean
- `U1`: Type constructors: list, vector, function (->), pair (*), tensor, handle, buffer
- `U2`: Propositions: Eq, <:, Bounded, Linear (proof types, erased at runtime)
- `UOmega`: Universe polymorphic (for generic functions)

**Type flags** (`hott_types.h`): Additional properties carried on types:

- `TYPE_FLAG_EXACT`: Scheme exactness (integer vs inexact)
- `TYPE_FLAG_LINEAR`: Must use exactly once (linear types)
- `TYPE_FLAG_PROOF`: Compile-time only, erased at runtime

**Compile-time values** (`dependent.h`): The `CTValue` class represents values known at compile time, used for:

- Array dimension indices (e.g., the 100 in `Vector<Float64, 100>`)
- Type-level naturals for dependent types
- Compile-time boolean flags
- Symbolic expressions that may be reducible at compile time

CTValue kinds: `Nat` (uint64_t), `Bool`, `Expr` (AST reference), `Unknown` (runtime-only).

---

## See Also

- [Memory Management (OALR System)](MEMORY_MANAGEMENT.md): Arena allocation, object headers, lifetimes
- [Vector Operations](VECTOR_OPERATIONS.md): Scheme vectors vs. tensors, heterogeneous vs. homogeneous
- [Automatic Differentiation](AUTODIFF.md): Dual numbers, AD nodes, computational graphs
- [Gradual typing guide](../guide/GRADUAL_TYPING.md): Annotations, what is checked where, function types, branch joins, loop typing, reading a diagnostic
- [ADR 0013 — One gradual type relation](../design/adr/0013-gradual-type-relation.md)
- [Compiler Architecture](COMPILER_ARCHITECTURE.md): Type checking pipeline, LLVM codegen
- [Exact Arithmetic](EXACT_ARITHMETIC.md): Bignums, rationals, numeric tower implementation
- [API Reference](../API_REFERENCE.md): Complete function reference with types
