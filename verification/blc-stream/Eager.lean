import EagerCode
import Normalizer

namespace Eager
open Verificatum.Lazy StreamLink StreamCore DelayedStream Residual
set_option maxRecDepth 16000
set_option maxHeartbeats 1200000

def every (F : Spec → Spec) : Spec where
  holds c := ∀ R, F R c
  expand h ok := fun R => (F R).expand h (ok R)

def impossible : Spec := ⟨fun _ => False, fun _ h => h.elim⟩
def outcome : Cut → Spec → Spec
  | .pending, _ => waiting
  | _, R => R

-- A pending wire can block a computation before its value continuation runs.
-- A source cell already received has a head value and a suspended CPS tail.
def value : Cut → Spec
  | .pending => impossible
  | .eof => flag false
  | .cell b t => cell (byteR b) (any ⟹ every (fun R => (value t ⟹ R) ⟹ outcome t R))

abbrev tailOf (t : Cut) := any ⟹ every (fun R => (value t ⟹ R) ⟹ outcome t R)
def bodyOf : Term → Term
  | .app _ (.lam body) => body
  | x => x

theorem ingressI (t : Cut) (R : Spec) (self : Recursive (bodyOf EagerCode.ingress) e c) :
    (stream false t ⟹ (value t ⟹ R) ⟹ outcome t R) c := by
  induction t generalizing c R with
  | pending =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs; apply fnI; intro k _
    exact waitingApp (waitingApp (varI rfl hs))
  | eof =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs; apply fnI; intro k hk
    exact branchFalse (varI rfl hs) (appE (varI rfl hk) noI)
  | cell b t ih =>
    obtain ⟨rec,hr,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs; apply fnI; intro k hk
    apply appE (A := any) _ trivial
    apply appE (selectCell (varI rfl hs))
    apply fnI; intro head hh; apply fnI; intro tail ht; apply fnI; intro dummy _
    apply appE (varI rfl hk)
    apply appE (B := cell (byteR b) (tailOf t)) (appE (pairI _ _) (varI rfl hh))
    apply fnI; intro unit _
    intro answer
    apply fnI; intro next hn
    exact appE (appE (varI rfl (ih answer hr)) (varI rfl ht)) (varI rfl hn)

theorem egressI (t : Cut) (self : Recursive (bodyOf EagerCode.egress) e c) :
    (value t ⟹ stream false t) c := by
  induction t generalizing c with
  | pending =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs; exact False.elim hs
  | eof =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs
    exact branchTrue (appE isNilEnd (varI rfl hs)) noI
  | cell b t ih =>
    obtain ⟨rec,hr,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro s hs
    apply branchFalse (appE (isNilCell _ _) (varI rfl hs))
    apply appE (appE (pairI _ _) (appE (carI _ _) (varI rfl hs)))
    have forceTail := appE (appE (cdrI (byteR b) (tailOf t)) (varI (e:=s::rec::e) (i:=0) rfl hs))
      (x:=Code.no) (A:=any) trivial
    have result := appE (forceTail (stream false t)) (varI (i:=1) rfl (ih hr))
    cases t <;> exact result

-- A concrete argument stack for symbolic execution of the emitted CPS redexes.
-- Returning an unknown function records precisely the argument it receives.
def withArg (x : C) (R : Spec) : Spec where
  holds c := ∃ b e, Wh c (.fn b e) ∧ R (.code b (x::e))
  expand step := fun ⟨b,e,h,k⟩ => ⟨b,e,step h,k⟩

def stack (xs : List C) (R : Spec) := xs.foldr withArg R

theorem push (ok : stack (.code x e::xs) R (.code f e)) :
    stack xs R (.code (.app f x) e) := by
  obtain ⟨b,d,h,ok⟩ := ok
  exact (stack xs R).expand (fun hv => Wh.appFn h hv) ok

theorem pop (ok : stack xs R (.code b (x::e))) :
    stack (x::xs) R (.code (.lam b) e) := ⟨_,_,.lam,ok⟩

theorem fetch (found : e[i]? = some x) (ok : stack xs R x) :
    stack xs R (.code (.var i) e) := varI found ok

theorem useArg (h : (A ⟹ B) c) (hx : A x) (next : ∀ d, B d → stack xs R d) :
    stack (x::xs) R c := by
  obtain ⟨b,e,h,k⟩ := h
  exact ⟨b,e,h,next _ (k _ hx)⟩

theorem lastArg (h : (A ⟹ R) c) (hx : stack [] A x) : stack [x] R c :=
  useArg h hx fun _ hr => hr

theorem onTrue (hc : flag true c) (h : stack xs R x) : stack (x::y::xs) R c := by
  obtain ⟨e,hc⟩ := hc
  exact ⟨_,_,hc,_,_,Wh.lam,varI rfl h⟩

theorem onFalse (hc : flag false c) (h : stack xs R y) : stack (x::y::xs) R c := by
  obtain ⟨e,hc⟩ := hc
  exact ⟨_,_,hc,_,_,Wh.lam,varI rfl h⟩

macro "walk_to " op:tacticSeq : tactic =>
  `(tactic| (repeat ((fail_if_success ($op)); first | apply fetch (by rfl) | apply pop | apply Eager.push))
            <;> ($op))

theorem takeTwo (h : (A ⟹ B ⟹ R) c) (a : stack [] A x) (b : stack [] B y) :
    stack [x,y] R c := useArg h a (fun _ hv => lastArg hv b)
theorem takeThree (h : (A ⟹ B ⟹ D ⟹ R) c) (a : stack [] A x) (b : stack [] B y)
    (d : stack [] D z) : stack [x,y,z] R c :=
  useArg h a (fun _ hv => takeTwo hv b d)
theorem testTrue (h : (A ⟹ flag true) c) (a : stack [] A x) (chosen : stack xs R y) :
    stack (x::y::z::xs) R c := useArg h a (fun _ hv => onTrue hv chosen)
theorem testFalse (h : (A ⟹ flag false) c) (a : stack [] A x) (chosen : stack xs R z) :
    stack (x::y::z::xs) R c := useArg h a (fun _ hv => onFalse hv chosen)

theorem forceCdr (H : Spec) (t : Cut) (R : Spec) (hs : stack [] (cell H (tailOf t)) s)
    (hk : stack [] (value t ⟹ R) k) :
    stack [s,unit,k] (outcome t R) (.code Code.cdr e) :=
  useArg (cdrI H (tailOf t)) hs (fun _ ht => useArg ht trivial (fun _ h => lastArg (h R) hk))

theorem mapOutcome (f : UInt8 → UInt8) (t : Cut) (R : Spec) :
    outcome (mapCut f t) R = outcome t R := by cases t <;> rfl
theorem throughOutcome (p : UInt8 → Bool) (t : Cut) (R : Spec) :
    outcome (throughCut p t) R = outcome t R := by cases t <;> rfl

abbrev callback (P : UInt8 → Spec) := allBytes (fun b =>
  every (fun R => byteR b ⟹ (P b ⟹ R) ⟹ R))

theorem mapped (f : UInt8 → UInt8) (t : Cut) (R : Spec)
    (self : Recursive (bodyOf EagerCode.mapFn) e c) :
    (callback (fun b => byteR (f b)) ⟹ value t ⟹ (value (mapCut f t) ⟹ R) ⟹ R) c := by
  induction t generalizing c R with
  | pending =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g _; apply fnI; intro s hs; exact False.elim hs
  | eof =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs; apply fnI; intro k hk
    change stack [] R _
    walk_to apply testTrue isNilEnd
    · walk_to exact hs
    · walk_to apply lastArg hk
      walk_to exact noI
  | cell b t ih =>
    obtain ⟨rec,hr,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs; apply fnI; intro k hk
    change stack [] R _
    walk_to apply testFalse (isNilCell (byteR b) (tailOf t))
    · walk_to exact hs
    · walk_to apply takeTwo (hg b R)
      · walk_to apply lastArg (carI (byteR b) (tailOf t))
        walk_to exact hs
      · apply fnI; intro head hh
        change stack [] R _
        walk_to apply lastArg hk
        walk_to apply takeTwo (pairI (byteR (f b)) (tailOf (mapCut f t)))
        · walk_to exact hh
        · walk_to apply fnI
          intro unit _
          intro answer; apply fnI; intro next hn
          change stack [] (outcome (mapCut f t) answer) _
          rw [mapOutcome]
          walk_to apply forceCdr (byteR b) t answer
          · walk_to exact hs
          · walk_to apply fnI
            intro tail ht
            change stack [] answer _
            walk_to apply takeThree (ih answer hr)
            · walk_to exact hg
            · walk_to exact ht
            · walk_to exact hn

theorem filtered (p : UInt8 → Bool) (t : Cut) (R : Spec)
    (self : Recursive (bodyOf EagerCode.throughFn) e c) :
    (callback (fun b => flag (p b)) ⟹ value t ⟹ (value (throughCut p t) ⟹ R) ⟹ R) c := by
  induction t generalizing c R with
  | pending =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g _; apply fnI; intro s hs; exact False.elim hs
  | eof =>
    obtain ⟨_,_,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs; apply fnI; intro k hk
    change stack [] R _
    walk_to apply testTrue isNilEnd
    · walk_to exact hs
    · walk_to apply lastArg hk
      walk_to exact noI
  | cell b t ih =>
    obtain ⟨rec,hr,h⟩ := unroll self
    apply Spec.expand _ h; apply fnI; intro g hg; apply fnI; intro s hs; apply fnI; intro k hk
    change stack [] R _
    walk_to apply testFalse (isNilCell (byteR b) (tailOf t))
    · walk_to exact hs
    · walk_to apply lastArg hk
      walk_to apply takeTwo (pairI (byteR b) (tailOf (if p b then .eof else throughCut p t)))
      · walk_to apply lastArg (carI (byteR b) (tailOf t))
        walk_to exact hs
      · walk_to apply fnI
        intro unit _ answer; apply fnI; intro next hn
        change stack [] (outcome (if p b then .eof else throughCut p t) answer) _
        walk_to apply takeTwo (hg b (outcome (if p b then .eof else throughCut p t) answer))
        · walk_to apply lastArg (carI (byteR b) (tailOf t))
          walk_to exact hs
        · walk_to apply fnI
          intro selected hsel
          change stack [] (outcome (if p b then .eof else throughCut p t) answer) _
          cases test : p b with
          | true =>
            simp only [test,↓reduceIte] at hn hsel ⊢
            walk_to apply onTrue hsel
            walk_to apply lastArg hn
            walk_to exact noI
          | false =>
            simp only [test,Bool.false_eq_true,↓reduceIte] at hn hsel ⊢
            walk_to apply onFalse hsel
            rw [throughOutcome]
            walk_to apply forceCdr (byteR b) t answer
            · walk_to exact hs
            · walk_to apply fnI
              intro tail ht
              change stack [] answer _
              walk_to apply takeThree (ih answer hr)
              · walk_to exact hg
              · walk_to exact ht
              · walk_to exact hn

private theorem lit13 : byteR 13 (.code (Code.byte 13) e) := by
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI
private theorem lit10 : byteR 10 (.code (Code.byte 10) e) := by
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

theorem equalityTrue (eqn : b = n) (hx : stack [] (byteR b) x) (hy : stack [] (byteR n) y)
    (chosen : stack xs R yesBranch) :
    stack (x::y::yesBranch::noBranch::xs) R (.code Code.byteEq e) := by
  subst n
  exact useArg (equalBytes b b) hx (fun _ h => useArg h hy
    (fun _ result => onTrue (by simpa using result) chosen))

theorem equalityFalse (ne : b ≠ n) (hx : stack [] (byteR b) x) (hy : stack [] (byteR n) y)
    (chosen : stack xs R noBranch) :
    stack (x::y::yesBranch::noBranch::xs) R (.code Code.byteEq e) :=
  useArg (equalBytes b n) hx (fun _ h => useArg h hy
    (fun _ result => onFalse (by simpa [beq_eq_false_iff_ne.mpr ne] using result) chosen))

theorem normalizeI : callback (fun b => byteR (cr b)) (.code EagerCode.normalize e) := by
  intro b R; apply fnI; intro x hx; apply fnI; intro k hk
  change stack [] R _
  by_cases hit : b = 13
  · subst b; walk_to apply equalityTrue (b:=13) rfl
    · walk_to exact hx
    · walk_to exact lit13
    · walk_to apply lastArg hk
      walk_to exact lit10
  · walk_to apply equalityFalse hit
    · walk_to exact hx
    · walk_to exact lit13
    · walk_to apply lastArg hk
      change stack [] (byteR (cr b)) _
      rw [show cr b = b by simp [cr,hit]]
      walk_to exact hx

-- The site is a predicate of two represented, finite octets. Fully forcing
-- equality before passing its Boolean to k and giving k the comparison thunk
-- have the same result spec for *any* answer spec. A pending or diverging
-- initializer cannot supply the two byteR premises.
private def comparison := Term.app (.app Code.byteEq (.var 2)) (.var 1)
def eagerEquality := Term.lam (.lam (.lam
  (.app (.app comparison (.app (.var 0) Code.yes)) (.app (.var 0) Code.no))))

theorem approvedSite : EagerCode.lineEnd = EagerCode.withEquality eagerEquality := rfl

theorem eagerEqualityI (a b : UInt8) (R : Spec) :
    (byteR a ⟹ byteR b ⟹ (flag (a == b) ⟹ R) ⟹ R) (.code eagerEquality env) := by
  apply fnI; intro x hx; apply fnI; intro y hy; apply fnI; intro k hk
  change stack [] R _
  by_cases hit : a = b
  · subst b; walk_to apply equalityTrue (b:=a) rfl
    · walk_to exact hx
    · walk_to exact hy
    · walk_to apply lastArg hk
      simpa [stack] using (yesI (e:=_))
  · walk_to apply equalityFalse hit
    · walk_to exact hx
    · walk_to exact hy
    · walk_to apply lastArg hk
      simp only [beq_eq_false_iff_ne.mpr hit]
      walk_to exact noI

-- A local proof obligation for replacing just the lifted equality site.
theorem predicateSite (liftOk : ∀ (b : UInt8) (R : Spec) env,
    (byteR b ⟹ byteR 10 ⟹ (flag (lf b) ⟹ R) ⟹ R) (.code lift env)) :
    callback (fun b => flag (lf b)) (.code (EagerCode.withEquality lift) env) := by
  intro b R; apply fnI; intro x hx; apply fnI; intro k hk
  change stack [] R _
  walk_to apply takeThree (liftOk b R _)
  · walk_to exact hx
  · walk_to exact lit10
  · walk_to exact hk

theorem lineEndI : callback (fun b => flag (lf b)) (.code EagerCode.lineEnd env) := by
  rw [approvedSite]
  exact predicateSite fun b R _ => eagerEqualityI b 10 R

theorem wrappedI (t : Cut) (f : Cut → Cut) (pending : f .pending = .pending)
    (A : Spec) (stageOk : ∀ e R, (A ⟹ value t ⟹ (value (f t) ⟹ R) ⟹ R) (.code stage e))
    (callbackOk : ∀ e, A (.code cb e)) :
    (stream false t ⟹ stream false (f t)) (.code (EagerCode.wrapped stage cb) env) := by
  apply fnI; intro s hs
  have shape : outcome t (stream false (f t)) = stream false (f t) := by
    cases t <;> simp [outcome,pending,stream]
  change stack [] (stream false (f t)) _
  rw [←shape]
  walk_to apply takeTwo (ingressI t (stream false (f t)) Recursive.root)
  · walk_to exact hs
  · walk_to apply fnI
    intro src hsrc; change stack [] (stream false (f t)) _
    walk_to apply takeThree (stageOk _ _)
    · walk_to exact callbackOk _
    · walk_to exact hsrc
    · walk_to exact egressI (f t) Recursive.root

theorem pResidual (t : Cut) :
    (stream false t ⟹ stream false (mapCut cr t)) (.code EagerCode.p env) := by
  rw [EagerCode.pWrapped]
  exact wrappedI t (mapCut cr) rfl _ (fun _ R => mapped cr t R Recursive.root) (fun _ => normalizeI)

theorem qResidual (t : Cut) :
    (stream false t ⟹ stream false (throughCut lf t)) (.code EagerCode.q env) := by
  rw [EagerCode.qWrapped]
  exact wrappedI t (throughCut lf) rfl _ (fun _ R => filtered lf t R Recursive.root) (fun _ => lineEndI)

theorem pqResidual (t : Cut) :
    (stream false t ⟹ stream false (denote firstLine t)) (.code EagerCode.pq env) := by
  rw [EagerCode.linkedBytes]
  exact linkI (fun _ => pResidual t) (fun _ => qResidual (mapCut cr t))

structure Correspondence (f : Cut → Cut) (term : Term) : Prop where
  normalized : StreamCorrect f term
  reachable : ∀ bs eof i, Next i (subject term bs eof)
    (observeCut i (f (bs.foldr Cut.cell (if eof then .eof else .pending))))
  replies : ∀ bs eof i, observation term bs eof i =
    observeCut i (f (bs.foldr Cut.cell (if eof then .eof else .pending)))

theorem correspondence (h : ∀ t e, (stream false t ⟹ stream false (f t)) (.code term e)) :
    Correspondence f term :=
  ⟨Normalizer.normalizerCorrect h, fun bs eof i => nextCut (targetCut h bs eof) i, allReplies h⟩

theorem pCorrect : Correspondence (mapCut cr) EagerCode.p := correspondence (fun t _ => pResidual t)
theorem qCorrect : Correspondence (throughCut lf) EagerCode.q := correspondence (fun t _ => qResidual t)
theorem pqCorrect : Correspondence (denote firstLine) EagerCode.pq := correspondence (fun t _ => pqResidual t)

theorem clients (gas : Nat) (port : Port) (script : List StreamLink.Event) :
    interact (single (observation EagerCode.pq)) gas port script =
    interact (single (source cr lf)) gas port script := by
  have h : observation EagerCode.pq = source cr lf := funext fun bs =>
    funext fun eof => funext fun i => pqCorrect.replies bs eof i
  rw [h]

def sourceProbe (f : Cut → Cut) : Probe := fun bs eof i =>
  observeCut i (f (bs.foldr Cut.cell (if eof then .eof else .pending)))

theorem Correspondence.probe (h : Correspondence f t) : observation t = sourceProbe f :=
  funext fun bs => funext fun eof => funext fun i => h.replies bs eof i

theorem separatedClients (gas : Nat) (pipe : Pipe) (script : List StreamLink.Event) :
    interact (separated (observation EagerCode.p) (observation EagerCode.q)) gas pipe script =
    interact (separated (sourceProbe (mapCut cr)) (sourceProbe (throughCut lf))) gas pipe script := by
  rw [pCorrect.probe, qCorrect.probe]

theorem compactAgreement :
    observation EagerCode.p = observation (compileEntry sourceP) ∧
    observation EagerCode.q = observation (compileEntry sourceQ) ∧
    observation EagerCode.pq = observation Residual.linked := by
  refine ⟨pCorrect.probe.trans ?_, qCorrect.probe.trans ?_, pqCorrect.probe.trans ?_⟩
  · exact (correspondence (f:=mapCut cr) (fun t _ => Residual.pResidual t)).probe.symm
  · exact (correspondence (f:=throughCut lf) (fun t _ => Residual.qResidual t)).probe.symm
  · exact (correspondence (f:=denote firstLine) (fun t _ => Residual.linkedResidual t)).probe.symm


end Eager
