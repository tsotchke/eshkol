import Interaction
import Core

namespace Residual
open StreamLink Verificatum.Lazy

-- Expansion consumes a finite weak-head derivation. Every use ultimately
-- constructs Wh/Spine evidence for the existing machine.
abbrev Expands (c d : C) := ∀ {v}, Wh d v → Wh c v

structure Spec where
  holds : C → Prop
  expand : ∀ {c d}, Expands c d → holds d → holds c

instance : CoeFun Spec (fun _ => C → Prop) := ⟨Spec.holds⟩

def any : Spec := ⟨fun _ => True, fun _ _ => trivial⟩
def arrow (A B : Spec) : Spec where
  holds c := ∃ b e, Wh c (.fn b e) ∧ ∀ x, A x → B (.code b (x::e))
  expand step := fun ⟨b,e,h,k⟩ => ⟨b,e,step h,k⟩
infixr:45 " ⟹ " => arrow

theorem fnI {A B : Spec} (k : ∀ x, A x → B (.code b (x::e))) :
    (A ⟹ B) (.code (.lam b) e) := ⟨_,_,.lam,k⟩
theorem appE {A B : Spec} (fok : (A ⟹ B) (.code f e)) (xok : A (.code x e)) :
    B (.code (.app f x) e) := by
  obtain ⟨b,d,h,k⟩ := fok
  exact B.expand (fun hv => Wh.appFn h hv) (k _ xok)
theorem varI {A : Spec} (lookup : e[i]? = some x) (hx : A x) : A (.code (.var i) e) :=
  A.expand (fun h => Wh.var lookup h) hx

def flag (yes : Bool) : Spec where
  holds c := ∃ e, Wh c (.fn (.lam (.var (if yes then 1 else 0))) e)
  expand step := fun ⟨e,h⟩ => ⟨e,step h⟩

def waiting : Spec where
  holds c := ∃ xs, Wh c (.neutral .need xs)
  expand step := fun ⟨xs,h⟩ => ⟨xs,step h⟩

theorem waitingApp (w : waiting (.code f e)) : waiting (.code (.app f x) e) := by
  obtain ⟨_,h⟩ := w
  exact ⟨_,.appNeutral h⟩

theorem chooseYes {R : Spec} (h : flag true c) : (R ⟹ any ⟹ R) c := by
  obtain ⟨d,h⟩ := h
  exact ⟨_,_,h,fun _ hx => fnI (fun _ _ => varI rfl hx)⟩
theorem chooseNo {R : Spec} (h : flag false c) : (any ⟹ R ⟹ R) c := by
  obtain ⟨d,h⟩ := h
  exact ⟨_,_,h,fun _ _ => fnI (fun _ hx => varI rfl hx)⟩

-- A realized cell exposes its two fields to any selector. This covers the
-- two field orders in the wire input constructor and the compiled pair.
def cell (H T : Spec) : Spec where
  holds c := ∃ x y e, Wh c (.fn (.app (.app (.var 0) x) y) e) ∧
    ∀ k, H (.code x (k::e)) ∧ T (.code y (k::e))
  expand step := fun ⟨x,y,e,h,k⟩ => ⟨x,y,e,step h,k⟩

theorem selectCell {H T R : Spec} (h : cell H T c) : ((H ⟹ T ⟹ R) ⟹ R) c := by
  obtain ⟨x,y,e,h,fields⟩ := h
  exact ⟨_,_,h, fun k hk => appE (appE (varI rfl hk) (fields k).1) (fields k).2⟩

-- A fundamental rule for the untyped Y in the actual lowering. Each
-- unfolding supplies another closure with the same rule. No evaluation of
-- the recursive invocation is assumed.
private def halfBody : Term := .app (.var 1) (.app (.var 0) (.var 0))
private def half := Term.lam halfBody
def yTerm := Term.lam (.app half half)

inductive Recursive (body : Term) (outer : List C) : C → Prop where
  | root : Recursive body outer (.code (.app yTerm (.lam body)) outer)
  | self (found : ctx[0]? = some arg) (h : Wh arg (.fn halfBody env))
      (f : env[0]? = some (.code (.lam body) outer)) :
      Recursive body outer (.code (.app (.var 0) (.var 0)) ctx)

theorem unroll (s : Recursive body outer c) :
    ∃ next, Recursive body outer next ∧ Expands c (.code body (next::outer)) := by
  let f := C.code (.lam body) outer
  cases s with
  | root =>
    let e := f::outer
    let a := C.code half e
    refine ⟨.code (.app (.var 0) (.var 0)) (a::e), .self rfl Wh.lam rfl, ?_⟩
    intro v h
    exact .appFn .lam (.appFn .lam (.appFn (.var rfl .lam) h))
  | @self ctx arg env found hv hf =>
    refine ⟨_, .self (ctx := C.code (.var 0) ctx :: env) rfl (.var found hv) hf, ?_⟩
    intro v h
    exact .appFn (.var found hv) (.appFn (.var hf .lam) h)


open StreamCore

theorem yesI : flag true (.code Code.yes e) := ⟨_,.lam⟩
theorem noI : flag false (.code Code.no e) := ⟨_,.lam⟩

theorem pairI (H T : Spec) : (H ⟹ T ⟹ cell H T) (.code Code.pair e) := by
  apply fnI; intro h hh; apply fnI; intro t ht
  exact ⟨_,_,_,Wh.lam,fun _ => ⟨varI rfl hh,varI rfl ht⟩⟩

theorem carI (H T : Spec) : (cell H T ⟹ H) (.code Code.car e) := by
  apply fnI; intro s hs
  obtain ⟨x,y,d,h,fields⟩ := hs
  let k := C.code Code.yes (s::e)
  have selected := (fields k).1
  exact H.expand (fun hv => Wh.appFn (.var rfl h) (.appFn
    (.appFn (.var rfl .lam) .lam) (.var rfl hv))) selected

theorem cdrI (H T : Spec) : (cell H T ⟹ T) (.code Code.cdr e) := by
  apply fnI; intro s hs
  obtain ⟨x,y,d,h,fields⟩ := hs
  let k := C.code Code.no (s::e)
  exact T.expand (fun hv => Wh.appFn (.var rfl h) (.appFn
    (.appFn (.var rfl .lam) .lam) (.var rfl hv))) (fields k).2

theorem isNilCell (H T : Spec) : (cell H T ⟹ flag false) (.code Code.isNil e) := by
  apply fnI; intro s hs
  exact appE (selectCell (varI rfl hs) |> fun f =>
    appE f (fnI (fun _ _ => fnI (fun _ _ => fnI (fun _ _ => noI)))) ) (A := any) trivial

theorem isNilEnd : (flag false ⟹ flag true) (.code Code.isNil e) := by
  apply fnI; intro s hs
  exact appE (appE (chooseNo (varI rfl hs)) trivial) yesI

theorem isNilWait : (waiting ⟹ waiting) (.code Code.isNil e) := by
  apply fnI; intro s hs
  exact waitingApp (waitingApp (varI rfl hs))

theorem forceI (A : Spec) : ((any ⟹ A) ⟹ A) (.code Code.force e) := by
  apply fnI; intro s hs; exact appE (varI rfl hs) trivial

theorem branchTrue {A : Spec} (hc : flag true (.code c e)) (hx : A (.code x e)) :
    A (.code (.app (.app c x) y) e) := appE (appE (chooseYes hc) hx) trivial
theorem branchFalse {A : Spec} (hc : flag false (.code c e)) (hy : A (.code y e)) :
    A (.code (.app (.app c x) y) e) := appE (appE (chooseNo hc) trivial) hy
theorem branchWait (hc : waiting (.code c e)) :
    waiting (.code (.app (.app c x) y) e) := waitingApp (waitingApp hc)

theorem streamConsI (A B : Spec) :
    (A ⟹ B ⟹ cell A B) (.code Code.streamCons e) := by
  apply fnI; intro h hh; apply fnI; intro t ht
  exact appE (appE (pairI A B) (varI rfl hh)) (varI rfl ht)

theorem streamCarI (A B : Spec) : (cell A B ⟹ A) (.code Code.streamCar e) := by
  apply fnI; intro s hs; exact appE (carI A B) (varI rfl hs)

theorem streamCdrI (A B : Spec) : (cell A (any ⟹ B) ⟹ B) (.code Code.streamCdr e) := by
  apply fnI; intro s hs; exact appE (forceI B) (appE (cdrI A _) (varI rfl hs))

def digits (b : UInt8) := (Verificatum.Link.byteBits b).map (· == '0')
def bits : List Bool → Spec
  | [] => flag false
  | b::bs => cell (flag b) (bits bs)
abbrev byteR (b : UInt8) := bits (digits b)

def accumulate (a : UInt8) (zero : Bool) : UInt8 := a*2 + (if zero then 0 else 1)

set_option maxRecDepth 32000 in
theorem digitValue (b : UInt8) : (digits b).foldl accumulate 0 = b := by
  have table : (List.range 256).all (fun n =>
    (digits n.toUInt8).foldl accumulate 0 == n.toUInt8) = true := by decide
  have ok := List.all_eq_true.mp table b.toNat (List.mem_range.mpr b.toNat_lt)
  simpa using ok

theorem digits_eq (b k : UInt8) : (digits b == digits k) = (b == k) := by
  by_cases eqn : digits b = digits k
  · have h := congrArg (List.foldl accumulate 0) eqn
    simp only [digitValue] at h
    simp [h]
  · have ne : b ≠ k := fun e => eqn (congrArg digits e)
    exact (beq_eq_false_iff_ne.mpr eqn).trans (beq_eq_false_iff_ne.mpr ne).symm

theorem wireBitsI (bs : List Char) :
    bits (bs.map (· == '0')) (bs.foldr (fun bit t => pair (if bit == '0' then yes else no) t) no) := by
  induction bs with
  | nil => exact ⟨_,.lam⟩
  | cons b bs ih =>
    refine ⟨_,_,_,Wh.lam, fun k => ⟨varI rfl ?_,varI rfl ih⟩⟩
    cases h : (b == '0') <;> simp only [h, Bool.false_eq_true, ↓reduceIte]
    all_goals exact ⟨_,.lam⟩

-- Equality recurses on the remaining bits of the two well-formed octets.
private def eqBody : Term := match Code.byteEq with
  | .app _ (.lam b) => b
  | _ => .var 0

private theorem bitCompare {e : List C} {a b : Term} {u v : Bool}
    (ha : flag u (.code a e)) (hb : flag v (.code b e)) :
    flag (u == v) (.code (.app (.app a b) (.app (.app b Code.no) Code.yes)) e) := by
  cases u <;> cases v
  · exact branchFalse ha (branchFalse hb yesI)
  · exact branchFalse ha (branchTrue hb noI)
  · exact branchTrue ha hb
  · exact branchTrue ha hb

theorem eqBits (xs ys : List Bool) (len : xs.length = ys.length)
    (self : Recursive eqBody e c) : (bits xs ⟹ bits ys ⟹ flag (xs == ys)) c := by
  induction xs generalizing ys c with
  | nil =>
    cases ys with
    | cons => simp at len
    | nil =>
      obtain ⟨s,_,red⟩ := unroll self
      apply Spec.expand _ red
      apply fnI; intro a ha; apply fnI; intro b hb
      exact branchTrue (appE isNilEnd (varI rfl ha)) yesI
  | cons u us ih =>
    cases ys with
    | nil => simp at len
    | cons v vs =>
      obtain ⟨s,hs,red⟩ := unroll self
      apply Spec.expand _ red
      apply fnI; intro a ha; apply fnI; intro b hb
      apply branchFalse (appE (isNilCell (flag u) (bits us)) (varI rfl ha))
      have test := bitCompare
        (appE (carI (flag u) (bits us)) (varI (e := b::a::s::e) (i := 1) rfl ha))
        (appE (carI (flag v) (bits vs)) (varI (e := b::a::s::e) (i := 0) rfl hb))
      by_cases eq : u = v
      · subst v
        simp only [BEq.rfl] at test
        apply branchTrue test
        rw [show (u::us == u::vs) = (us == vs) by simp [List.cons_beq_cons]]
        have recur := ih vs (by simpa using len) hs
        exact appE (appE (varI rfl recur) (appE (cdrI _ _) (varI rfl ha)))
          (appE (cdrI _ _) (varI rfl hb))
      · have neq : (u == v) = false := by simpa using eq
        rw [neq] at test
        have result : (u::us == v::vs) = false := by simp [List.cons_beq_cons, neq]
        rw [result]
        exact branchFalse test noI

theorem equalBytes (b k : UInt8) :
    (byteR b ⟹ byteR k ⟹ flag (b == k)) (.code Code.byteEq e) := by
  rw [← digits_eq]
  exact eqBits _ _ (by simp [digits,Verificatum.Link.byteBits]) Recursive.root

end Residual
