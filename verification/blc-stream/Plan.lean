import Realizers

namespace WordPlan
open Verificatum.Lazy StreamLink Verificatum.Link StreamRealizers Residual StreamCore DelayedStream

set_option maxRecDepth 32000

inductive Letter where | a | b deriving DecidableEq, Repr
abbrev Word := List Letter

-- Only generators, identity and binary composition are admitted.
inductive Expr where
  | gen (s : Letter) | unit | join (u v : Expr)
def eval (op : M → M → M) (one : M) (v : Letter → M) : Expr → M
  | .gen s => v s
  | .unit => one
  | .join x y => op (eval op one v x) (eval op one v y)

def plan := Expr.join (.join (.gen .a) (.gen .a)) (.gen .b)
def render : Expr → String
  | .gen .a => "a" | .gen .b => "b" | .unit => "identity"
  | .join u v => "(compose " ++ render u ++ " " ++ render v ++ ")"
theorem admittedSource : "(define (plan compose identity a b)\n  " ++ render plan ++ ")\n" =
    (include_str "plan.esk") := by decide

def reify := eval (· ++ ·) ([] : Word) (fun s => [s])
theorem aab : reify plan = [.a, .a, .b] := rfl

theorem natural (h : M → N) (one : M) (unit : N) (op : M → M → M) (mul : N → N → N)
    (hu : h one = unit) (hm : ∀ x y, h (op x y) = mul (h x) (h y)) (v : Letter → M) (e : Expr) :
    h (eval op one v e) = eval mul unit (h ∘ v) e := by
  induction e <;> simp [eval, *, Function.comp_def]

-- Lists are the executable free monoid. Supply the three ordinary monoid laws.
section Monoid
variable (mul : M → M → M) (one : M) (v : Letter → M)
def liftWord (w : Word) := w.foldr (fun s rest => mul (v s) rest) one
variable (assoc : ∀ x y z, mul (mul x y) z = mul x (mul y z))
variable (left : ∀ x, mul one x = x) (right : ∀ x, mul x one = x)

include assoc left in
theorem liftAppend (u w : Word) : liftWord mul one v (u ++ w) =
    mul (liftWord mul one v u) (liftWord mul one v w) := by
  induction u with
  | nil => exact (left _).symm
  | cons letter t ih =>
    simp only [List.cons_append, liftWord, List.foldr_cons] at *
    rw [ih, assoc]

include assoc left right in
theorem recovery (e : Expr) : liftWord mul one v (reify e) = eval mul one v e := by
  have h := natural (liftWord mul one v) [] one (· ++ ·) mul rfl
    (liftAppend mul one v assoc left) (fun s => [s]) e
  simpa [reify, Function.comp_def, liftWord, right] using h

theorem liftUnique (h : Word → M) (empty : h [] = one)
    (append : ∀ u w, h (u ++ w) = mul (h u) (h w)) (single : ∀ s, h [s] = v s) :
    ∀ w, h w = liftWord mul one v w := by
  intro w; induction w with
  | nil => exact empty
  | cons s t ih => calc
      h (s :: t) = mul (h [s]) (h t) := append [s] t
      _ = _ := by rw [single, ih]; rfl
end Monoid

def seqFn (f g : X → X) := g ∘ f
def action (v : Letter → X → X) := liftWord seqFn id v
theorem actionRecovery (v : Letter → X → X) (e : Expr) :
    action v (reify e) = eval seqFn id v e :=
  recovery _ _ _ (fun _ _ _ => rfl) (fun _ => rfl) (fun _ => rfl) e

def seqCode (u v : Term) : Term := .app (.app Compose v) u
def callback (code : Letter → Term) := liftWord seqCode Providers.identity code

theorem callbackClosed (code : Letter → Term) (hc : ∀ s, inScope 0 (code s)) (w : Word) :
    inScope 0 (callback code w) := by
  induction w with
  | nil => rfl
  | cons s t ih =>
    exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨composeClosed,ih⟩,hc s⟩

theorem callbackOK (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (ok : ∀ s e, mapper (v s) (.code (code s) e)) (w : Word) (e : List C) :
    mapper (action v w) (.code (callback code w) e) := by
  induction w generalizing e with
  | nil => exact Providers.idOK
  | cons s t ih => exact composeCallback (v s) (action v t) (ok s) ih

-- Raw terms are representatives. The fold and direct interpretations may
-- associate differently; both carry the same byte-function specification.
def direct (code : Letter → Term) := eval seqCode Providers.identity code
theorem directOK (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (ok : ∀ s e, mapper (v s) (.code (code s) e)) (p : Expr) (e : List C) :
    mapper (eval seqFn id v p) (.code (direct code p) e) := by
  induction p generalizing e with
  | unit => exact Providers.idOK
  | gen s => exact ok s e
  | join l r hl hr => exact composeCallback (eval seqFn id v l) (eval seqFn id v r) hl hr

theorem directClosed (code : Letter → Term) (hc : ∀ s, inScope 0 (code s)) (p : Expr) :
    inScope 0 (direct code p) := by
  induction p with
  | unit => rfl
  | gen s => exact hc s
  | join _ _ hl hr => exact Bool.and_eq_true_iff.mpr ⟨Bool.and_eq_true_iff.mpr ⟨composeClosed, hr⟩, hl⟩

-- This includes identity and reassociation of qualified callbacks at the
-- mapped stream observation. No quotient or comparison of term bytes is needed.
theorem equalWords (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (hc : ∀ s, inScope 0 (code s)) (ok : ∀ s e, mapper (v s) (.code (code s) e))
    (p q : Expr) (same : reify p = reify q) :
    observation (.app Map (direct code p)) = observation (.app Map (direct code q)) := by
  have cert (r : Expr) := (map_realizes (eval seqFn id v r) (direct code r)
    (directClosed code hc r) (directOK code v ok r)).2.probe
  have eqn := (actionRecovery v p).symm.trans ((congrArg (action v) same).trans (actionRecovery v q))
  exact (cert p).trans (eqn ▸ (cert q).symm)

theorem associationDistinct : seqCode (seqCode Providers.identity Providers.identity) Providers.identity ≠
    seqCode Providers.identity (seqCode Providers.identity Providers.identity) := by decide

theorem mappedPlan (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (hc : ∀ s, inScope 0 (code s)) (ok : ∀ s e, mapper (v s) (.code (code s) e)) (p : Expr) :
    Eager.Correspondence (mapCut (eval seqFn id v p)) (.app Map (callback code (reify p))) := by
  rw [←actionRecovery]
  exact (map_realizes _ _ (callbackClosed code hc _) (callbackOK code v ok _)).2

-- Church words leave a and b bound outside x. First letter acts first.
def body (acc : Term) : Word → Term
  | [] => acc
  | s :: w => body (.app (.var (match s with | .a => 2 | .b => 1)) acc) w
def church (w : Word) : Term := .lam (.lam (.lam (body (.var 0) w)))
theorem churchClosed (w : Word) : inScope 0 (church w) := by
  suffices ∀ (t : Term), inScope 3 t → inScope 3 (body t w) from this _ rfl
  induction w with
  | nil => exact fun _ h => h
  | cons s _ ih =>
    intro t ht; apply ih
    cases s <;> exact Bool.and_eq_true_iff.mpr ⟨rfl,ht⟩

-- Quantify over all represented values of an arbitrary carrier.
private def each (S : X → Spec) : Spec where
  holds c := ∀ x, S x c
  expand step ok x := (S x).expand step (ok x)
private def stepSpec (R : X → Spec) (f : X → X) := each (fun x => R x ⟹ R (f x))

private theorem bodyOK (R : X → Spec) (v : Letter → X → X)
    (ha : stepSpec R (v .a) ca) (hb : stepSpec R (v .b) cb)
    (w : Word) (x : X) (acc : Term) (hx : R x (.code acc (cx::cb::ca::env))) :
    R (action v w x) (.code (body acc w) (cx::cb::ca::env)) := by
  induction w generalizing x acc with
  | nil => exact hx
  | cons s t ih =>
    apply ih (x := v s x)
    cases s with
    | a => exact appE (varI rfl (ha x)) hx
    | b => exact appE (varI rfl (hb x)) hx

theorem churchOperator (R : X → Spec) (v : Letter → X → X) (w : Word) (x : X) :
    (stepSpec R (v .a) ⟹ stepSpec R (v .b) ⟹ R x ⟹ R (action v w x)) (.code (church w) env) := by
  apply fnI; intro ca ha; apply fnI; intro cb hb; apply fnI; intro cx hx
  exact bodyOK R v ha hb w x (.var 0) (varI rfl hx)

def supply (w : Word) (a b : Term) : Term := .app (.app (church w) a) b
theorem churchOK (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (ok : ∀ s e, mapper (v s) (.code (code s) e)) (w : Word) :
    mapper (action v w) (.code (supply w (code .a) (code .b)) env) := by
  intro x
  exact appE (appE (churchOperator byteR v w x) (ok .a _)) (ok .b _)

theorem mappedChurch (code : Letter → Term) (v : Letter → UInt8 → UInt8)
    (hc : ∀ s, inScope 0 (code s)) (ok : ∀ s e, mapper (v s) (.code (code s) e)) (w : Word) :
    Eager.Correspondence (mapCut (action v w)) (.app Map (supply w (code .a) (code .b))) :=
  (map_realizes (action v w) (supply w (code .a) (code .b)) (Bool.and_eq_true_iff.mpr
    ⟨Bool.and_eq_true_iff.mpr ⟨churchClosed w,hc .a⟩,hc .b⟩) (fun _ => churchOK code v ok w)).2

def zero : Term := .lam (Code.byte 0)
theorem zeroOK : mapper (fun _ => 0) (.code zero env) := by
  intro x; apply fnI; intro _ _
  change byteR (0 : UInt8) (.code (Code.byte 0) _)
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

def generators : Letter → Term | .a => zero | .b => Providers.flipHigh
def functions : Letter → UInt8 → UInt8 | .a => fun _ => 0 | .b => Providers.flip
theorem generatorsClosed (s : Letter) : inScope 0 (generators s) := by cases s <;> rfl
theorem generatorsOK (s : Letter) (e : List C) : mapper (functions s) (.code (generators s) e) := by
  cases s with | a => exact zeroOK | b => exact Providers.flipOK

theorem orderControl (x : UInt8) : action functions (reify plan) x = 128 ∧
    action functions (reify plan).reverse x = 0 := by
  change Providers.flip 0 = 128 ∧ (0 : UInt8) = 0
  decide
example : action (X := Nat) (fun | .a => Nat.succ | .b => (3 * ·)) (reify plan) 0 = 6 := rfl

-- Re-run the same Church artifact in a word algebra. A word is represented
-- by a function prepending its bytes to any wire tail (a difference list).
def ascii : Letter → UInt8 | .a => 97 | .b => 98
def prepend (w : Word) (t : Cut) := w.foldr (fun s rest => Cut.cell (ascii s) rest) t
private def wordR (w : Word) := each (fun t => stream false t ⟹ stream false (prepend w t))
def snoc (s : Letter) (w : Word) : Word := w ++ [s]
theorem actSnoc (w acc : Word) : action snoc w acc = acc ++ w := by
  induction w generalizing acc with
  | nil => simp [action, liftWord]
  | cons s t ih =>
    change action snoc t (acc ++ [s]) = acc ++ s :: t
    rw [ih, List.append_assoc]; rfl

def pushLetter (s : Letter) : Term := .lam (.lam (.app (.var 1)
  (.app (.app Code.pair (Code.byte (ascii s))) (.var 0))))
private theorem asciiOK (s : Letter) : byteR (ascii s) (.code (Code.byte (ascii s)) e) := by
  cases s <;> repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI
-- Representation of every uniform binary-action family on small carriers.
-- Naturality at the free action suffices; no claim about arbitrary BLC terms.
abbrev Family := (X : Type) → (Letter → X → X) → X → X
def recoverWord (p : Family) : Word := p Word snoc []
theorem recoverEncoded (w : Word) : recoverWord (fun _ v x => action v w x) = w := by
  exact (actSnoc w []).trans (List.nil_append w)
theorem parametricWord (p : Family)
    (uniform : ∀ (X : Type) (v : Letter → X → X) (x : X) (h : Word → X),
      h [] = x → (∀ s w, h (snoc s w) = v s (h w)) → h (recoverWord p) = p X v x)
    (X : Type) (v : Letter → X → X) (x : X) : action v (recoverWord p) x = p X v x := by
  apply uniform X v x (fun w => action v w x) rfl
  intro s w
  have h := liftAppend seqFn id v (fun _ _ _ => rfl) (fun _ => rfl) w [s]
  exact congrFun h x

theorem churchAab : church (reify plan) =
    .lam (.lam (.lam (.app (.var 1) (.app (.var 2) (.app (.var 2) (.var 0)))))) := rfl

private theorem pushOK (s : Letter) : stepSpec wordR (snoc s) (.code (pushLetter s) e) := by
  intro w; apply fnI; intro d hd; intro t; apply fnI; intro c hc
  change stream false (prepend (w ++ [s]) t) _
  simp only [prepend, List.foldr_append, List.foldr_cons, List.foldr_nil]
  exact appE (varI rfl (hd (.cell (ascii s) t)))
    (appE (appE (pairI _ _) (asciiOK s)) (varI rfl hc))

def spell (w : Word) : Term := .app (supply w (pushLetter .a) (pushLetter .b)) Providers.identity
theorem spellCorrect (w : Word) : Eager.Correspondence (prepend w) (spell w) := by
  apply Eager.correspondence
  intro t e
  have empty : wordR [] (.code Providers.identity e) := by
    intro tail; apply fnI; intro x hx; exact varI rfl hx
  have spelled := appE (appE (appE (churchOperator wordR snoc w [])
    (pushOK .a)) (pushOK .b)) empty
  rw [actSnoc, List.nil_append] at spelled
  exact spelled t

end WordPlan
