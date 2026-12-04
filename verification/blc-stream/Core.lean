import Link
import Stream

namespace StreamCore
open Verificatum.Lazy

-- Resolved, curried expressions. Source bindings are represented by Lean
-- binders. A fixed point binds its own name; delay introduces no source name.
inductive Expr (V : Type) where
  | var (v : V)
  | lam (body : V → Expr V)
  | app (f x : Expr V)
  | let1 (value : Expr V) (body : V → Expr V)
  | branch (test yes no : Expr V)
  | fixpoint (body : V → Expr V)
  | delay (body : Expr V)

private def y : Term :=
  let half := Term.lam (.app (.var 1) (.app (.var 0) (.var 0)))
  .lam (.app half half)

-- Bound variables carry de Bruijn levels while lowering. Source globals have
-- already been resolved and inlined. The fresh thunk binder shifts the depth.
def lower (depth : Nat) : Expr Nat → Term
  | .var level => .var (depth - level - 1)
  | .lam body => .lam (lower (depth+1) (body depth))
  | .app f x => .app (lower depth f) (lower depth x)
  | .let1 x body => .app (.lam (lower (depth+1) (body depth))) (lower depth x)
  | .branch c a b => .app (.app (lower depth c) (lower depth a)) (lower depth b)
  | .fixpoint body => .app y (.lam (lower (depth+1) (body depth)))
  | .delay body => .lam (lower (depth+1) body)

-- Only source binders enter the visible set. In particular, the administrative
-- binder introduced by delay must never capture a source reference.
def Bound (visible : List Nat) (depth : Nat) : Expr Nat → Prop
  | .var i => i ∈ visible
  | .lam f | .fixpoint f => Bound (depth :: visible) (depth+1) (f depth)
  | .app f x => Bound visible depth f ∧ Bound visible depth x
  | .let1 x f => Bound visible depth x ∧ Bound (depth :: visible) (depth+1) (f depth)
  | .branch c a b => Bound visible depth c ∧ Bound visible depth a ∧ Bound visible depth b
  | .delay body => Bound visible (depth+1) body

private theorem enterScope (valid : ∀ i ∈ vs, i < d) :
    ∀ i ∈ d :: vs, i < d+1 := by
  intro i hi
  rcases List.mem_cons.mp hi with rfl | old
  · omega
  · exact Nat.lt_succ_of_lt (valid i old)

theorem lowerScoped (e : Expr Nat) (d : Nat) (vs : List Nat) (valid : ∀ i ∈ vs, i < d)
    (ok : Bound vs d e) : Verificatum.Link.inScope d (lower d e) := by
  induction e generalizing d vs with
  | var i => have h := valid i ok; simp [lower, Verificatum.Link.inScope]; omega
  | lam _ ih => exact ih d (d+1) _ (enterScope valid) ok
  | app _ _ hf hx =>
    exact Bool.and_eq_true_iff.mpr ⟨hf d vs valid ok.1, hx d vs valid ok.2⟩
  | let1 _ _ hx hf =>
    exact Bool.and_eq_true_iff.mpr ⟨hf d (d+1) _ (enterScope valid) ok.2, hx d vs valid ok.1⟩
  | branch _ _ _ hc ha hb =>
    exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr
      ⟨hc d vs valid ok.1, ha d vs valid ok.2.1⟩, hb d vs valid ok.2.2⟩
  | fixpoint _ ih =>
    have hy : Verificatum.Link.inScope d y := by simp [y, Verificatum.Link.inScope]
    exact Bool.and_eq_true_iff.mpr ⟨hy, ih d (d+1) _ (enterScope valid) ok⟩
  | delay _ ih => exact ih (d+1) vs (fun i h => Nat.lt_succ_of_lt (valid i h)) ok

-- The following definitions preserve the call boundaries of the source. In
-- particular, stream-cdr applies force and stream-map delays the recursive call.
private abbrev E := Expr Nat
private def fn (k : E → E) : E := .lam (fun x => k (.var x))
private def recFn (k : E → E) : E := .fixpoint (fun self => k (.var self))
private def bind (x : E) (k : E → E) : E := .let1 x (fun v => k (.var v))
local infixl:65 " ⋅ " => Expr.app

private def yes := fn fun a => fn fun _ => a
private def no := fn fun _ => fn fun b => b
private def pair := fn fun a => fn fun b => fn fun k => k ⋅ a ⋅ b
private def car := fn fun s => s ⋅ yes
private def cdr := fn fun s => s ⋅ no
private def isNil := fn fun s => s ⋅ (fn fun _ => fn fun _ => fn fun _ => no) ⋅ yes
private def force := fn fun p => p ⋅ no

private def byteEq := recFn fun self => fn fun a => fn fun b =>
  .branch (isNil ⋅ a) yes
    (.branch (car ⋅ a ⋅ (car ⋅ b) ⋅ (car ⋅ b ⋅ no ⋅ yes))
      (self ⋅ (cdr ⋅ a) ⋅ (cdr ⋅ b)) no)

private def byte (b : UInt8) : E :=
  (List.range 8).foldl (fun tail i =>
    pair ⋅ (if b.toNat.testBit i then no else yes) ⋅ tail) no

private def streamNull := fn fun s => isNil ⋅ s
private def streamCons := fn fun h => fn fun t => pair ⋅ h ⋅ t
private def streamCar := fn fun s => car ⋅ s
private def streamCdr := fn fun s => force ⋅ (cdr ⋅ s)

private def streamMap := recFn fun self => fn fun f => fn fun s =>
  .branch (streamNull ⋅ s) no
    (streamCons ⋅ (f ⋅ (streamCar ⋅ s)) ⋅ (.delay (self ⋅ f ⋅ (streamCdr ⋅ s))))

private def through := recFn fun self => fn fun stop => fn fun s =>
  .branch (streamNull ⋅ s) no
    (bind (streamCar ⋅ s) fun head => streamCons ⋅ head ⋅
      (.delay (.branch (stop ⋅ head) no (self ⋅ stop ⋅ (streamCdr ⋅ s)))))

private def normalize := fn fun b => .branch (byteEq ⋅ b ⋅ byte 13) (byte 10) b
private def lineEnd := fn fun b => byteEq ⋅ b ⋅ byte 10
def sourceP := fn fun s => streamMap ⋅ normalize ⋅ s
def sourceQ := fn fun s => through ⋅ lineEnd ⋅ s
private def nulEnd := fn fun b => byteEq ⋅ b ⋅ byte 0
def sourceRecord0 := fn fun s => through ⋅ nulEnd ⋅ s

private def unpackWire := recFn fun self => fn fun s =>
  .branch (isNil ⋅ s) no (pair ⋅ (car ⋅ s) ⋅ (.delay (self ⋅ (cdr ⋅ s))))
private def packWire := recFn fun self => fn fun s =>
  .branch (isNil ⋅ s) no (pair ⋅ (car ⋅ s) ⋅ (self ⋅ (force ⋅ (cdr ⋅ s))))

def compileEntry (entry : E) := Verificatum.Link.link (lower 0 unpackWire)
  (Verificatum.Link.link (lower 0 entry) (lower 0 packWire))

theorem compileClosed (entry : E) (admitted : Bound [] 0 entry) :
    Verificatum.Link.inScope 0 (compileEntry entry) := by
  apply Verificatum.Link.closedLink (by rfl)
  exact Verificatum.Link.closedLink (lowerScoped entry 0 [] (by simp) admitted) (by rfl)

-- Closed subprograms of the qualification, exposed for the residual proofs.
namespace CodeExpr
abbrev yes := StreamCore.yes
abbrev no := StreamCore.no
end CodeExpr
namespace Code
def yes := lower 0 StreamCore.yes
def no := lower 0 StreamCore.no
def pair := lower 0 StreamCore.pair
def car := lower 0 StreamCore.car
def cdr := lower 0 StreamCore.cdr
def isNil := lower 0 StreamCore.isNil
def force := lower 0 StreamCore.force
def byteEq := lower 0 StreamCore.byteEq
def streamNull := lower 0 StreamCore.streamNull
def streamCons := lower 0 StreamCore.streamCons
def streamCar := lower 0 StreamCore.streamCar
def streamCdr := lower 0 StreamCore.streamCdr
def streamMap := lower 0 StreamCore.streamMap
def through := lower 0 StreamCore.through
def unpackWire := lower 0 StreamCore.unpackWire
def packWire := lower 0 StreamCore.packWire
def byte (b : UInt8) := lower 0 (StreamCore.byte b)
def normalize := lower 0 StreamCore.normalize
def lineEnd := lower 0 StreamCore.lineEnd
def nulEnd := lower 0 StreamCore.nulEnd
end Code

-- A finite observation can ask for an output byte at an index, or completion
-- immediately after that many bytes. An open cut has a neutral tail, so the
-- target receives no representation of EOF until the writer closes.
inductive Answer where
  | byte (b : UInt8)
  | complete
deriving DecidableEq

def answerAt : DelayedStream.Cut → Nat → Option Answer
  | .eof, 0 => some .complete
  | .cell b _, 0 => some (.byte b)
  | .cell _ rest, n+1 => answerAt rest n
  | _, _ => none

def cellValue (head tail : Term) := Term.lam
  (.app (.app (.var 0) (ren Nat.succ head)) (ren Nat.succ tail))

def byteValue (b : UInt8) :=
  (List.range 8).foldl (fun tail i =>
    cellValue (lower 0 (if b.toNat.testBit i then no else yes)) tail) (lower 0 no)

def inputTerm : DelayedStream.Cut → Term
  | .pending => .var 0
  | .eof => lower 0 no
  | .cell b rest => cellValue (byteValue b) (inputTerm rest)

def expected : Answer → Term
  | .complete => lower 0 yes
  | .byte b => byteValue b

-- Failures of the wire-list shape test produce a distinct neutral. Selection
-- of a byte only demands the spine up to that cell and its eight-bit value.
def query (s : Term) (index : Nat) (answer : Answer) : Term :=
  let guardNil := fun empty nonempty => Term.app (.app (.app (lower 0 isNil) s) empty) nonempty
  match index with
  | 0 => match answer with
    | .complete => guardNil (lower 0 yes) (.var 1)
    | .byte _ => guardNil (.var 1) (.app (lower 0 car) s)
  | n+1 => guardNil (.var 1) (query (.app (lower 0 cdr) s) n answer)

def observesWithin (budget : Nat) (entry : Term) (input : DelayedStream.Cut)
    (index : Nat) (answer : Answer) : Bool :=
  let observation := query (.app entry (inputTerm input)) index answer
  run closureView budget (.seek 0 (initial observation) [] []) == some (expected answer)

-- The compiler obligation discharged in Normalizer. The source denotes an independently
-- specified stream transformation. Quantification over finite cuts checks
-- intermediate output and completion with an open writer. Fuel is existential.
def StreamCorrect (source : DelayedStream.Cut → DelayedStream.Cut) (artifact : Term) : Prop :=
  ∀ input index answer, answerAt (source input) index = some answer ↔
    ∃ k, observesWithin k artifact input index answer = true

-- The source exhibits early completion under arbitrary future input.
example (tail : DelayedStream.Cut) :
    answerAt (DelayedStream.denote DelayedStream.firstLine (.cell 97 (.cell 13 tail))) 2 =
      some .complete := rfl

-- Executable checks on the actual resolved artifacts. A failed budget cannot
-- establish absence of a possible observation.
private def prefixGate : Bool :=
  let linked := Verificatum.Link.link (compileEntry sourceP) (compileEntry sourceQ)
  let first := DelayedStream.Cut.cell 97 .pending
  let stopped := DelayedStream.Cut.cell 97 (.cell 13 .pending)
  observesWithin 200000 linked first 0 (.byte 97) &&
    observesWithin 200000 linked stopped 1 (.byte 10) &&
    observesWithin 200000 linked stopped 2 .complete

#eval show IO Unit from do
  unless prefixGate do throw (IO.userError "compiled stream missed a required open-input observation")

end StreamCore
