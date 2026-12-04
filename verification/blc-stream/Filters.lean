import Residual

namespace Residual
open StreamLink Verificatum.Lazy StreamCore DelayedStream

def stream (promised : Bool) : Cut → Spec
  | .eof => flag false
  | .pending => waiting
  | .cell b t => cell (byteR b) (if promised then any ⟹ stream promised t else stream promised t)

def allBytes (P : UInt8 → Spec) : Spec where
  holds c := ∀ b, P b c
  expand h ok := fun b => (P b).expand h (ok b)
abbrev mapper (f : UInt8 → UInt8) := allBytes (fun b => byteR b ⟹ byteR (f b))
abbrev predicate (p : UInt8 → Bool) := allBytes (fun b => byteR b ⟹ flag (p b))

private def bodyOf : Term → Term
  | .app _ (.lam body) => body
  | t => t

theorem unpack (t : Cut) (k : Recursive (bodyOf Code.unpackWire) e c) :
    (stream false t ⟹ stream true t) c := by
  induction t generalizing c with
  | eof =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    exact branchTrue (appE isNilEnd (varI rfl hs)) noI
  | pending =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    exact branchWait (appE isNilWait (varI rfl hs))
  | cell b t ih =>
    obtain ⟨k',hk,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    apply branchFalse (appE (isNilCell _ _) (varI rfl hs))
    apply appE (appE (pairI _ _) (appE (carI _ _) (varI rfl hs)))
    apply fnI; intro dummy _
    exact appE (varI rfl (ih hk)) (appE (cdrI _ _) (varI rfl hs))

theorem pack (t : Cut) (k : Recursive (bodyOf Code.packWire) e c) :
    (stream true t ⟹ stream false t) c := by
  induction t generalizing c with
  | eof =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    exact branchTrue (appE isNilEnd (varI rfl hs)) noI
  | pending =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    exact branchWait (appE isNilWait (varI rfl hs))
  | cell b t ih =>
    obtain ⟨_,hk,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro s hs
    apply branchFalse (appE (isNilCell _ _) (varI rfl hs))
    exact appE (appE (pairI _ _) (appE (carI _ _) (varI rfl hs)))
      (appE (varI rfl (ih hk)) (appE (forceI _) (appE (cdrI _ _) (varI rfl hs))))

private theorem streamNullEnd : (flag false ⟹ flag true) (.code Code.streamNull e) := by
  apply fnI; intro s hs; exact appE isNilEnd (varI rfl hs)
private theorem streamNullWait : (waiting ⟹ waiting) (.code Code.streamNull e) := by
  apply fnI; intro s hs; exact appE isNilWait (varI rfl hs)
private theorem streamNullCell : (cell H T ⟹ flag false) (.code Code.streamNull e) := by
  apply fnI; intro s hs; exact appE (isNilCell _ _) (varI rfl hs)

theorem mapped (f : UInt8 → UInt8) (t : Cut) (k : Recursive (bodyOf Code.streamMap) e c) :
    (mapper f ⟹ stream true t ⟹ stream true (mapCut f t)) c := by
  induction t generalizing c with
  | eof =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    exact branchTrue (appE streamNullEnd (varI rfl hs)) noI
  | pending =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    exact branchWait (appE streamNullWait (varI rfl hs))
  | cell b t ih =>
    obtain ⟨_,hk,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    apply branchFalse (appE streamNullCell (varI rfl hs))
    apply appE (appE (streamConsI _ _) (appE (varI rfl (hg b)) (appE (streamCarI _ _) (varI rfl hs))))
    apply fnI; intro dummy _
    exact appE (appE (varI rfl (ih hk)) (varI rfl hg)) (appE (streamCdrI _ _) (varI rfl hs))

theorem filtered (p : UInt8 → Bool) (t : Cut) (k : Recursive (bodyOf Code.through) e c) :
    (predicate p ⟹ stream true t ⟹ stream true (throughCut p t)) c := by
  induction t generalizing c with
  | eof =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    exact branchTrue (appE streamNullEnd (varI rfl hs)) noI
  | pending =>
    obtain ⟨_,_,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    exact branchWait (appE streamNullWait (varI rfl hs))
  | cell b t ih =>
    obtain ⟨_,hk,h⟩ := unroll k
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs
    apply branchFalse (appE streamNullCell (varI rfl hs))
    apply appE (A := byteR b) _ (appE (streamCarI _ _) (varI rfl hs))
    apply fnI; intro head hh
    apply appE (appE (streamConsI _ _) (varI rfl hh))
    apply fnI; intro dummy _
    have callback : (byteR b ⟹ flag (p b)) g := hg b
    cases test : p b with
    | true =>
      simp only [test, ↓reduceIte] at *
      apply branchTrue _ noI
      exact appE (varI rfl callback) (varI rfl hh)
    | false =>
      simp only [test, Bool.false_eq_true, ↓reduceIte] at *
      apply branchFalse
      · exact appE (varI rfl callback) (varI rfl hh)
      · exact appE (appE (varI rfl (ih hk)) (varI rfl hg)) (appE (streamCdrI _ _) (varI rfl hs))


-- These are the two literals reachable in the resolved source. Input bytes
-- range over all octets in equalBytes.
private theorem lit13 : byteR 13 (.code (Code.byte 13) e) := by
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

private theorem lit10 : byteR 10 (.code (Code.byte 10) e) := by
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

private theorem normalizeI : mapper cr (.code Code.normalize e) := by
  intro b; apply fnI; intro x hx
  have test := appE (appE (equalBytes b 13) (varI (e := x::e) (i := 0) rfl hx)) lit13
  by_cases h : b = 13
  · subst b; exact branchTrue test lit10
  · rw [beq_eq_false_iff_ne.mpr h] at test
    rw [show cr b = b by simp [cr,h]]
    exact branchFalse (x := Code.byte 10) test (varI (i := 0) rfl hx)

private theorem lineEndI : predicate lf (.code Code.lineEnd e) := by
  intro b; apply fnI; intro x hx
  exact appE (appE (equalBytes b 10) (varI rfl hx)) lit10

theorem sourcePI (t : Cut) : (stream true t ⟹ stream true (mapCut cr t))
    (.code (lower 0 sourceP) e) := by
  apply fnI; intro s hs
  exact appE (appE (mapped cr t Recursive.root) normalizeI) (varI rfl hs)

theorem sourceQI (t : Cut) : (stream true t ⟹ stream true (throughCut lf t))
    (.code (lower 0 sourceQ) e) := by
  apply fnI; intro s hs
  exact appE (appE (filtered lf t Recursive.root) lineEndI) (varI rfl hs)

private theorem lit0 : byteR 0 (.code (Code.byte 0) e) := by
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

private theorem nulEndI : predicate (· == 0) (.code Code.nulEnd e) := by
  intro b; apply fnI; intro x hx
  exact appE (appE (equalBytes b 0) (varI rfl hx)) lit0

theorem sourceRecord0I (t : Cut) : (stream true t ⟹ stream true (throughCut (· == 0) t))
    (.code (lower 0 sourceRecord0) e) := by
  apply fnI; intro s hs
  exact appE (appE (filtered (· == 0) t Recursive.root) nulEndI) (varI rfl hs)

theorem linkI {A B D : Spec}
    (pOk : ∀ env, (A ⟹ B) (.code p env)) (qOk : ∀ env, (B ⟹ D) (.code q env)) :
    (A ⟹ D) (.code (Verificatum.Link.link p q) e) := by
  apply fnI; intro x hx; exact appE (qOk _) (appE (pOk _) (varI rfl hx))

theorem compiledI (t : Cut) (f : Cut → Cut)
    (entryOk : ∀ e, (stream true t ⟹ stream true (f t)) (.code (lower 0 entry) e)) :
    (stream false t ⟹ stream false (f t)) (.code (compileEntry entry) env) :=
  linkI (fun _ => unpack t Recursive.root)
    (fun _ => linkI entryOk (fun _ => pack (f t) Recursive.root))

theorem pResidual (t : Cut) :
    (stream false t ⟹ stream false (mapCut cr t)) (.code (compileEntry sourceP) env) :=
  compiledI t (mapCut cr) (fun _ => sourcePI t)

theorem qResidual (t : Cut) :
    (stream false t ⟹ stream false (throughCut lf t)) (.code (compileEntry sourceQ) env) :=
  compiledI t (throughCut lf) (fun _ => sourceQI t)

abbrev linked := Verificatum.Link.link (compileEntry sourceP) (compileEntry sourceQ)

theorem linkedResidual (t : Cut) :
    (stream false t ⟹ stream false (denote firstLine t)) (.code linked env) :=
  linkI (fun _ => pResidual t) (fun _ => qResidual (mapCut cr t))


theorem listCell (ok : cell H T c) :
    ∃ head tail, Look c listArgs .cell [head,tail] ∧ H head ∧ T tail := by
  obtain ⟨x,y,e,h,fields⟩ := ok
  let fieldEnv := cellHandler::e
  let env := C.tag .nil :: C.code y fieldEnv :: C.code x fieldEnv :: [C.tag .cell]
  have select : Wh (.code (.app (.app (.var 0) x) y) fieldEnv)
      (.fn (.app (.app (.var 3) (.var 2)) (.var 1))
        [C.code y fieldEnv,C.code x fieldEnv,.tag .cell]) :=
    .appFn (.appFn (.var rfl .lam) .lam) .lam
  refine ⟨.code (.var 2) env,.code (.var 1) env,⟨⟨_,h,.fn select (.fn ?_ .nil)⟩⟩,
    varI rfl (fields cellHandler).1,varI rfl (fields cellHandler).2⟩
  · exact .appNeutral (.appNeutral (.var rfl .tag))

theorem listEnd (ok : flag false c) : Look c listArgs .nil [] := by
  obtain ⟨_,h⟩ := ok
  exact ⟨⟨_,h,.fn .lam (.fn (.var rfl .tag) .nil)⟩⟩

theorem listWait (ok : waiting c) : ∃ args, Look c listArgs .need args := by
  obtain ⟨_,h⟩ := ok
  exact ⟨_,⟨⟨_,h,.neutral (.neutral .nil)⟩⟩⟩

private theorem readBit (ok : flag b c) : Look c bitArgs (if b then .zero else .one) [] := by
  obtain ⟨_,h⟩ := ok
  cases b <;> exact ⟨⟨_,h,.fn .lam (.fn (.var rfl .tag) .nil)⟩⟩

theorem octetFields (bs : List Bool) (ok : bits bs c) (a : UInt8) :
    Octet bs.length a c (.write (bs.foldl accumulate a)) := by
  induction bs generalizing a c with
  | nil => exact .nil (listEnd ok)
  | cons b bs ih =>
    obtain ⟨head,tail,h,hb,ht⟩ := listCell ok
    cases b with
    | true => simpa [accumulate] using Octet.zero h (readBit hb) (ih ht (a*2))
    | false => exact .one h (readBit hb) (ih ht (a*2+1))

theorem readByte (ok : byteR b c) : Octet 8 0 c (.write b) := by
  have h := octetFields (digits b) ok 0
  simpa [digitValue,show (digits b).length = 8 by simp [digits,Verificatum.Link.byteBits]] using h

theorem inputR (bs : List UInt8) (eof : Bool) :
    stream false (bs.foldr Cut.cell (if eof then .eof else .pending)) (inputList bs eof) := by
  induction bs with
  | nil =>
    cases eof
    · exact ⟨_,Wh.tag⟩
    · exact ⟨_,Wh.lam⟩
  | cons b bs ih =>
    exact ⟨_,_,_,Wh.lam, fun _ => ⟨varI rfl (wireBitsI (Verificatum.Link.byteBits b)), varI rfl ih⟩⟩

-- The target cursor is the actual tail closure delivered to the observer.
-- Every transition includes finite pre-output computation and octet decoding.
inductive Consumed : List UInt8 → C → C → Prop where
  | nil : Consumed [] c c
  | cons : Look c listArgs .cell [h,t] → Octet 8 0 h (.write b) →
      Consumed bs t rest → Consumed (b::bs) c rest

theorem residualAfter (bs : List UInt8) (ok : stream false (bs.foldr Cut.cell t) c) :
    ∃ rest, Consumed bs c rest ∧ stream false t rest := by
  induction bs generalizing c with
  | nil => exact ⟨_,.nil,ok⟩
  | cons b bs ih =>
    obtain ⟨_,_,seen,v,tail⟩ := listCell ok
    obtain ⟨rest,steps,rel⟩ := ih tail
    exact ⟨rest,.cons seen (readByte v) steps,rel⟩

theorem nextCut (ok : stream false t c) (i : Nat) : Next i c (observeCut i t) := by
  induction t generalizing c i with
  | eof => cases i <;> exact .stop (listEnd ok)
  | pending => obtain ⟨_,h⟩ := listWait ok; cases i <;> exact .demand h
  | cell b rest ih =>
    obtain ⟨_,_,h,v,tail⟩ := listCell ok
    cases i with
    | zero => exact .emit h (readByte v)
    | succ n => exact .skip h (ih tail n)

theorem targetCut {f : Cut → Cut}
    (compiled : ∀ t env, (stream false t ⟹ stream false (f t)) (.code program env))
    (bs : List UInt8) (eof : Bool) :
    stream false (f (bs.foldr Cut.cell (if eof then .eof else .pending))) (subject program bs eof) :=
  appE (compiled _ _) (varI rfl (inputR bs eof))

theorem allReplies {f : Cut → Cut}
    (compiled : ∀ t env, (stream false t ⟹ stream false (f t)) (.code program env))
    (bs : List UInt8) (eof : Bool) (i : Nat) :
    observation program bs eof i = observeCut i (f (bs.foldr Cut.cell (if eof then .eof else .pending))) := by
  have h := nextCut (targetCut compiled bs eof) i
  have ex := Exists.intro _ h
  simp only [observation, dite_eq_left ex]
  exact ex.choose_spec.unique h

theorem observations : observation linked = source cr lf := by
  funext bs eof i
  exact allReplies (f := denote firstLine) (fun t _ => linkedResidual t) bs eof i

-- Equality holds for every remaining port, including the continuation after
-- accept supplies a byte or EOF, and any remaining finite client script.
theorem interactions (gas : Nat) (port : Port) (script : List StreamLink.Event) :
    interact (single (observation linked)) gas port script =
      interact (single (source cr lf)) gas port script := by rw [observations]

theorem tickUnique (a : Tick sourceState s) (b : Tick sourceState t) : s = t := by
  cases a <;> cases b <;> first | rfl | (congr 2; grind)

-- Each list/bit look is strongly normalizing up to its observer tag. The
-- deterministic machine cannot silently diverge instead of delivering it.
theorem lookTerminates (look : Look c args k fields) :
    Acc (fun next now => Tick now next) (Control.eval c,args) := by
  have finish : Acc (fun next now => Tick now next)
      (Control.returned (.neutral k fields), ([] : List C)) := Acc.intro _ (by intro _ edge; cases edge)
  have lift {x y : Control × List C} (steps : Steps x y) : Acc (fun next now => Tick now next) y →
      Acc (fun next now => Tick now next) x := by
    induction steps with
    | refl => exact id
    | cons edge _ ih =>
      intro done
      exact Acc.intro _ (fun _ another => tickUnique edge another ▸ ih done)
  exact lift look.ticks finish

end Residual
