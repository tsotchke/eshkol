import Plan

namespace WordSub
open Verificatum.Lazy Verificatum.Link WordPlan StreamRealizers StreamLink Residual DelayedStream

def images (u v : Word) : Letter → Word | .a => u | .b => v
def replace (w u v : Word) := w.flatMap (images u v)
theorem identityLaw (w : Word) : replace w [.a] [.b] = w := by
  induction w with
  | nil => rfl
  | cons c w ih => cases c <;> simp_all [replace, images]

theorem compositionLaw (w u v r s : Word) :
    replace (replace w u v) r s = replace w (replace u r s) (replace v r s) := by
  unfold replace
  rw [List.flatMap_assoc]
  congr 1; funext c; cases c <;> rfl

theorem actionReplace (f : Letter → X → X) (w u v : Word) :
    action f (replace w u v) = action (fun c => action f (images u v c)) w := by
  induction w with
  | nil => rfl
  | cons c w ih =>
    change action f (images u v c ++ replace w u v) = _
    rw [show action f (images u v c ++ replace w u v) = seqFn (action f (images u v c))
        (action f (replace w u v)) from liftAppend seqFn id f (fun _ _ _ => rfl) (fun _ => rfl) _ _, ih]
    rfl

def two (t a b : Term) : Term := .app (.app t a) b
def three (t a b x : Term) : Term := .app (two t a b) x
private def under3 (t : Term) : Term := .lam (.lam (.lam t))
private def inner : Term := three (.var 5)
  (two (.var 4) (.var 2) (.var 1)) (two (.var 3) (.var 2) (.var 1)) (.var 0)
def Subst : Term := under3 (under3 inner)
def applySub (w u v : Term) := three Subst w u v
theorem closedSub : inScope 0 Subst := rfl
theorem appliedClosed (hw : inScope 0 w) (hu : inScope 0 u) (hv : inScope 0 v) :
    inScope 0 (applySub w u v) := by simp [applySub, three, two, inScope, closedSub, hw, hu, hv]

-- Finite paths in Verificatum's existing deterministic normal-order step.
private inductive Steps : Term → Term → Prop where
  | stop : Steps t t
  | next : step t = some u → Steps u v → Steps t v
private theorem Steps.trans (p : Steps t u) (q : Steps u v) : Steps t v := by
  induction p with | stop => exact q | next h _ ih => exact .next h (ih q)
private theorem Steps.map (k : Term → Term)
    (hk : ∀ t u, step t = some u → step (k t) = some (k u)) (p : Steps t u) :
    Steps (k t) (k u) := by
  induction p with | stop => exact .stop | next h _ ih => exact .next (hk _ _ h) ih
private theorem Steps.fuel (p : Steps t u) (normal : step u = none) :
    ∃ n, reference n t = some u := by
  induction p with
  | stop => exact ⟨1, by simp [reference, normal]⟩
  | next h _ ih => obtain ⟨n,hn⟩ := ih normal; exact ⟨n+1, by simp [reference,h,hn]⟩

private def walk (a b : Term) (acc : Term) : Word → Term
  | [] => acc
  | s :: w => walk a b (.app (match s with | .a => a | .b => b) acc) w
private theorem walking (w : Word) (x : Term) : walk (.var 2) (.var 1) x w = body x w := by
  induction w generalizing x with
  | nil => rfl
  | cons s t ih => cases s <;> exact ih _
private theorem walkSub (s : Sub) (a b x : Term) (w : Word) :
    sub s (walk a b x w) = walk (sub s a) (sub s b) (sub s x) w := by
  induction w generalizing x with
  | nil => rfl
  | cons c w ih => cases c <;> exact ih _
private theorem walkRen (r : Ren) (a b x : Term) (w : Word) :
    ren r (walk a b x w) = walk (ren r a) (ren r b) (ren r x) w := by
  induction w generalizing x with
  | nil => rfl
  | cons c w ih => cases c <;> exact ih _
private theorem churchRen (r : Ren) (w : Word) : ren r (church w) = church w := by
  simp only [church, ←walking, ren, walkRen]; rfl
private theorem churchSub (s : Sub) (w : Word) : sub s (church w) = church w := by
  simp only [church, ←walking, sub, walkSub]; rfl

-- Three head contractions, with simultaneous capture-avoiding substitution.
private theorem enter3 (t : Term) (s : Sub) (a b x : Term) :
    Steps (three (sub s (under3 t)) a b x) (sub (push x (push b (push a s))) t) := by
  let t1 := sub (push a s) (.lam (.lam t))
  let t2 := sub (push b (push a s)) (.lam t)
  apply Steps.next (u := .app (.app t1 b) x)
  · exact congrArg (fun z => some (Term.app (.app z b) x)) (enter_binder (.lam (.lam t)) s a)
  apply Steps.next (u := .app t2 x)
  · exact congrArg (fun z => some (Term.app z x)) (enter_binder (.lam t) (push a s) b)
  apply Steps.next _ .stop
  change some (beta _ _) = _
  rw [enter_binder]

private theorem church3 (w : Word) (a b x : Term) :
    Steps (three (church w) a b x) (walk a b x w) := by
  have h := enter3 (body (.var 0) w) Term.var a b x
  change Steps (three (sub Term.var (church w)) a b x) _ at h
  simpa only [churchSub, ←walking, walkSub, sub, push] using h

private theorem bodyAppend (w v : Word) (x : Term) : body x (w ++ v) = body (body x w) v := by
  induction w generalizing x with | nil => rfl | cons _ _ ih => exact ih _
private theorem bodyMap (w : Word) (p : Steps t u) : Steps (body t w) (body u w) := by
  induction w generalizing t u with
  | nil => exact p
  | cons s w ih =>
    apply ih
    exact p.map (.app (.var _) ·) (fun t u h => by simp [step, h])

private theorem expandWalk (w u v : Word) (p : Steps t x) :
    Steps (walk (two (church u) (.var 2) (.var 1)) (two (church v) (.var 2) (.var 1)) t w)
      (body x (replace w u v)) := by
  induction w generalizing t x with
  | nil => exact p
  | cons c w ih =>
    change Steps _ (body x (images u v c ++ replace w u v))
    rw [bodyAppend]
    apply ih
    cases c <;> exact (by
      apply Steps.trans (church3 _ _ _ _)
      rw [walking]; exact bodyMap _ p)

private theorem bodyNormal (w : Word) (h : step x = none) : step (body x w) = none := by
  induction w generalizing x with
  | nil => exact h
  | cons c w ih => apply ih; simp [step,h]

theorem canonical (w u v : Word) :
    ∃ n, reference n (applySub (church w) (church u) (church v)) = some (church (replace w u v)) := by
  have start := enter3 (under3 inner) Term.var (church w) (church u) (church v)
  change Steps (applySub (church w) (church u) (church v)) _ at start
  let lift3 (p : Term) := under3 p
  have under (t u : Term) (h : step t = some u) : step (lift3 t) = some (lift3 u) := by
    simp [lift3, under3, step, h]
  have core := (church3 w (two (church u) (.var 2) (.var 1))
    (two (church v) (.var 2) (.var 1)) (.var 0)).trans (expandWalk w u v .stop)
  have red := core.map lift3 under
  -- Captured word arguments are closed, so raising them under a,b,x fixes them.
  apply Steps.fuel (start.trans ?_)
  · change step (under3 (body (.var 0) (replace w u v))) = none
    simp [under3,step,bodyNormal _ (show step (.var 0) = none by rfl)]
  · simp only [under3, inner, three, two, sub, upSub, push, churchRen, ren]
    exact red

-- Package the existing Church operator specification so it can be supplied
-- again after an application of Subst, before any normalization takes place.
private def each (S : X → Spec) : Spec where
  holds c := ∀ x, S x c
  expand h ok x := (S x).expand h (ok x)
private def unary (R : X → Spec) (f : X → X) := each (fun x => R x ⟹ R (f x))
private def wordSpec (R : X → Spec) (f : Letter → X → X) (w : Word) := each fun x =>
  unary R (f .a) ⟹ unary R (f .b) ⟹ R x ⟹ R (action f w x)
def Represents (t : Term) (w : Word) :=
  ∀ (X : Type) (R : X → Spec) (f : Letter → X → X) e, wordSpec R f w (.code t e)

theorem encoded (w : Word) : Represents (church w) w := by
  intro X R f e x; exact churchOperator R f w x

private theorem subOperator (R : X → Spec) (f : Letter → X → X) (w u v : Word) :
    (wordSpec R (fun c => action f (images u v c)) w ⟹ wordSpec R f u ⟹
     wordSpec R f v ⟹ wordSpec R f (replace w u v)) (.code Subst e) := by
  apply fnI; intro cw hw; apply fnI; intro cu hu; apply fnI; intro cv hv
  intro x; apply fnI; intro a ha; apply fnI; intro b hb; apply fnI; intro z hz
  let env := z::b::a::cv::cu::cw::e
  have left : unary R (action f u) (.code (two (.var 4) (.var 2) (.var 1)) env) := by
    intro y; exact appE (appE (varI rfl (hu y)) (varI rfl ha)) (varI rfl hb)
  have right : unary R (action f v) (.code (two (.var 3) (.var 2) (.var 1)) env) := by
    intro y; exact appE (appE (varI rfl (hv y)) (varI rfl ha)) (varI rfl hb)
  rw [actionReplace]
  exact appE (appE (appE (varI rfl (hw x)) left) right) (varI rfl hz)

theorem application (hw : Represents tw w) (hu : Represents tu u) (hv : Represents tv v) :
    Represents (applySub tw tu tv) (replace w u v) := by
  intro X R f e
  exact appE (appE (appE (subOperator R f w u v) (hw X R _ e)) (hu X R f e)) (hv X R f e)

theorem identityCanonical (w : Word) :
    ∃ n, reference n (applySub (church w) (church [.a]) (church [.b])) = some (church w) := by
  simpa only [identityLaw] using canonical w [.a] [.b]

-- Explicit normalization diagram for both parenthesizations. First normalize
-- the indicated inner applications, then normalize the outer application.
abbrev NormalizesTo (t : Term) (w : Word) := ∃ n, reference n t = some (church w)
def onWords (w u v : Word) := applySub (church w) (church u) (church v)
theorem compositionSquare (w u v r s : Word) :
    let l := replace w u v
    let ur := replace u r s
    let vr := replace v r s
    let result := replace w ur vr
    (NormalizesTo (onWords w u v) l ∧ NormalizesTo (onWords l r s) result) ∧
    (NormalizesTo (onWords u r s) ur ∧ NormalizesTo (onWords v r s) vr ∧
      NormalizesTo (onWords w ur vr) result) :=
  ⟨⟨canonical w u v, compositionLaw w u v r s ▸ canonical (replace w u v) r s⟩,
   ⟨canonical u r s, canonical v r s, canonical w _ _⟩⟩

theorem composed (hw : Represents tw w) (hu : Represents tu u) (hv : Represents tv v)
    (hr : Represents tr r) (hs : Represents ts s) :
    let result := replace w (replace u r s) (replace v r s)
    Represents (applySub (applySub tw tu tv) tr ts) result ∧
    Represents (applySub tw (applySub tu tr ts) (applySub tv tr ts)) result := by
  exact ⟨compositionLaw w u v r s ▸ application (application hw hu hv) hr hs,
    application hw (application hu hr hs) (application hv hr hs)⟩

def mapped (t a b : Term) : Term := .app Map (two t a b)
theorem mappedCorrect (h : Represents t w) (hc : inScope 0 t)
    (f : Letter → UInt8 → UInt8) (c : Letter → Term) (cc : ∀ i, inScope 0 (c i))
    (ok : ∀ i e, mapper (f i) (.code (c i) e)) :
    Eager.Correspondence (mapCut (action f w)) (mapped t (c .a) (c .b)) := by
  apply (map_realizes _ _ (show inScope 0 (two t (c .a) (c .b)) from
    Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨hc,cc .a⟩,cc .b⟩) _).2
  intro e x
  exact appE (appE (h _ byteR f e x) (ok .a e)) (ok .b e)

theorem mappedAgreement (hp : Represents p w) (hq : Represents q w)
    (pc : inScope 0 p) (qc : inScope 0 q)
    (f : Letter → UInt8 → UInt8) (c : Letter → Term) (cc : ∀ i, inScope 0 (c i))
    (ok : ∀ i e, mapper (f i) (.code (c i) e)) :
    observation (mapped p (c .a) (c .b)) = observation (mapped q (c .a) (c .b)) :=
  (mappedCorrect hp pc f c cc ok).probe.trans (mappedCorrect hq qc f c cc ok).probe.symm

def thueMorse : Nat → Word
  | 0 => [.a]
  | n+1 => replace (thueMorse n) [.a,.b] [.b,.a]
def iterateCode : Nat → Term
  | 0 => church [.a]
  | n+1 => applySub (iterateCode n) (church [.a,.b]) (church [.b,.a])
theorem iterateOK (n : Nat) : Represents (iterateCode n) (thueMorse n) := by
  induction n with | zero => exact encoded _ | succ _ ih => exact application ih (encoded _) (encoded _)
theorem iterateClosed (n : Nat) : inScope 0 (iterateCode n) := by
  induction n with | zero => rfl | succ _ ih => exact appliedClosed ih (churchClosed _) (churchClosed _)

end WordSub
