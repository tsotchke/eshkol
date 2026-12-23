import Eager
import Strict

namespace Selective
open Verificatum.Lazy StreamLink StreamCore DelayedStream Residual Eager
set_option maxRecDepth 32000
set_option maxHeartbeats 3000000

inductive Stage where | identity | mapper | through
deriving Repr, DecidableEq

def contract : Stage → Cut → Cut
  | .identity => id
  | .mapper => mapCut cr
  | .through => throughCut lf

-- Peel the strict wire adapter. The checker reconstructs the entire adapter
-- and checks it against the supplied artifact before accepting a certificate.
def extract : Term → Option Term
  | .lam (.app _ (.lam (.app (.app entry _) _))) => some entry
  | _ => none

def wrap (entry : Term) : Term :=
  .lam (.app (.app EagerCode.ingress (.var 0)) (.lam (.app (.app entry (.var 0)) EagerCode.egress)))

def body : Stage → Term
  | .identity => .app (.var 0) (.var 1)
  | .mapper => core EagerCode.p
  | .through => core EagerCode.q
where
  core (t : Term) := match extract t with
    | some (.lam (.lam b)) => b
    | _ => .var 0

def after (s : Stage) := wrap (.lam (.lam (body s)))

-- CPS passes a returned value to the operand continuation, then binds it.
-- Both new de Bruijn positions must be absent from the body, including below lambdas.
def bindUnused (v b : Term) : Term :=
  .app (.lam (.app (.lam (ren (· + 2) b)) (.var 0))) v
-- Evaluating an identity callback on a literal also has finite silent return evidence.
def identityFn : Term := .lam (.lam (.app (.var 0) (.var 1)))
def bindIdentity (v b : Term) : Term :=
  let ret := Term.lam (.app (.lam (ren (· + 4) b)) (.var 0))
  .app (.lam (.app (.lam (.app (.app (.var 1) (.var 0)) ret)) v)) identityFn

def before (s : Stage) (computed : Bool) (v : Term) :=
  wrap (.lam (.lam (if computed then bindIdentity v (body s) else bindUnused v (body s))))

theorem administrative (v b : Term) (e args : List C) :
    StreamStrict.Silent 6 (.eval (.code (bindUnused v b) e), args)
      (.eval (.code (ren (· + 2) b) (.code (.var 0) (.code v e :: e) :: .code v e :: e)), args) :=
  .cons trivial .push (.cons trivial .lam (.cons trivial .beta
    (.cons trivial .push (.cons trivial .lam (.cons trivial .beta .nil)))))

theorem identityAdministrative (v b : Term) (e args : List C) :
    ∃ d, StreamStrict.Silent 20 (.eval (.code (bindIdentity v b) e), args)
      (.eval (.code (ren (· + 4) b) d), args) := by
  exact ⟨_, .cons trivial .push (.cons trivial .lam (.cons trivial .beta
    (.cons trivial .push (.cons trivial .lam (.cons trivial .beta
    (.cons trivial .push (.cons trivial .push (.cons trivial (.lookup rfl)
    (.cons trivial .lam (.cons trivial .beta (.cons trivial .lam (.cons trivial .beta
    (.cons trivial .push (.cons trivial (.lookup rfl) (.cons trivial .lam (.cons trivial .beta
    (.cons trivial .push (.cons trivial .lam (.cons trivial .beta .nil)))))))))))))))))))⟩

def Discharged (computed : Bool) (v b : Term) : Prop :=
  ∀ e args : List C, ∃ d, StreamStrict.Silent (if computed then 20 else 6)
    (.eval (.code (if computed then bindIdentity v b else bindUnused v b) e), args)
    (.eval (.code (ren (· + (if computed then 4 else 2)) b) d), args)

theorem discharge (mode : Bool) (v b : Term) : Discharged mode v b := by
  intro e args
  cases mode with
  | false => exact ⟨_, administrative v b e args⟩
  | true => exact identityAdministrative v b e args

-- This is the strict backend's return of an already constructed value.
theorem valueReturns (v : Term) (e : List C) :
    StreamStrict.Returns (.code (.lam (.app (.var 0) (ren Nat.succ v))) e)
      (.code (ren Nat.succ v) (StreamStrict.port :: e)) 4 :=
  .cons trivial .lam (.cons trivial .beta (.cons trivial .push (.cons trivial (.lookup rfl) .nil)))

theorem valueErasure (v : Term) (e : List C) (k : C) (u : StreamStrict.State) :
    let i := C.code (.lam (.app (.var 0) (ren Nat.succ v))) e
    StreamStrict.Exposes (StreamStrict.start (StreamStrict.plug (StreamStrict.discard k) i)
      (StreamStrict.discard k)) u ↔ StreamStrict.Exposes (.eval k, []) u :=
  StreamStrict.erase_observation_iff (valueReturns v e) k u

private theorem adapter (t : Cut) (f : Cut → Cut) (pending : f .pending = .pending)
    (entryOk : ∀ e R, (value t ⟹ (value (f t) ⟹ R) ⟹ R) (.code inner e)) :
    (stream false t ⟹ stream false (f t)) (.code (wrap inner) env) := by
  apply fnI; intro s hs
  have shape : outcome t (stream false (f t)) = stream false (f t) := by
    cases t <;> simp [outcome,pending,stream]
  change stack [] (stream false (f t)) _
  rw [←shape]
  walk_to apply takeTwo (ingressI t (stream false (f t)) Recursive.root)
  · walk_to exact hs
  · walk_to apply fnI
    intro src hsrc; change stack [] (stream false (f t)) _
    walk_to apply takeTwo (entryOk _ _)
    · walk_to exact hsrc
    · walk_to exact egressI (f t) Recursive.root

private theorem prior (s : Stage) (computed : Bool) (v : Term) : Correspondence (contract s) (before s computed v) := by
  apply correspondence; intro t e
  apply adapter t _ (by cases s <;> rfl)
  intro env R
  apply fnI; intro x hx; apply fnI; intro k hk
  change stack [] R _
  cases computed <;>
    cases s with
    | identity =>
      walk_to apply lastArg hk
      walk_to exact hx
    | mapper =>
      walk_to apply takeThree (mapped cr t R Recursive.root)
      · walk_to exact normalizeI
      · walk_to exact hx
      · walk_to exact hk
    | through =>
      walk_to apply takeThree (filtered lf t R Recursive.root)
      · walk_to exact lineEndI
      · walk_to exact hx
      · walk_to exact hk

private theorem nextStage (s : Stage) : Correspondence (contract s) (after s) := by
  cases s with
  | mapper => exact pCorrect
  | through => exact qCorrect
  | identity =>
    apply correspondence; intro t e
    apply adapter t _ rfl; intro env R
    apply fnI; intro x hx; apply fnI; intro k hk; change stack [] R _
    walk_to apply lastArg hk
    walk_to exact hx

inductive Evidence where | octet (n : UInt8) | closure | identityOctet (n : UInt8)
deriving Repr

def computed : Evidence → Bool
  | .identityOctet _ => true
  | _ => false

def eligible : Evidence → Term → Bool
  | .octet n, v | .identityOctet n, v => v == Code.byte n
  | .closure, .lam _ => true
  | .closure, _ => false

def initializer : Bool → Term → Option Term
  | true, .lam (.lam (.app (.lam (.app _ v)) _)) => some v
  | false, .lam (.lam (.app _ v)) => some v
  | _, _ => none

def check (s : Stage) (evidence : Evidence) (old new : List UInt8) : Bool :=
  match Verificatum.Link.artifact (Verificatum.Link.unpackBytes old) with
  | some t => match (extract t).bind (initializer (computed evidence)) with
    | some v => (t == before s (computed evidence) v) && eligible evidence v && (old == Verificatum.Link.encodeBytes (before s (computed evidence) v)) &&
                  (new == Verificatum.Link.encodeBytes (after s))
    | none => false
  | none => false

theorem checked (h : check s evidence old new = true) :
    ∃ v, eligible evidence v = true ∧ Discharged (computed evidence) v (body s) ∧
      Verificatum.Link.artifact (Verificatum.Link.unpackBytes old) = some (before s (computed evidence) v) ∧
      Verificatum.Link.artifact (Verificatum.Link.unpackBytes new) = some (after s) ∧ old = Verificatum.Link.encodeBytes (before s (computed evidence) v) ∧
      new = Verificatum.Link.encodeBytes (after s) ∧
      StreamCorrect (contract s) (before s (computed evidence) v) ∧ StreamCorrect (contract s) (after s) ∧
      observation (before s (computed evidence) v) = observation (after s) := by
  unfold check at h
  split at h <;> try contradiction
  rename_i t decoded
  split at h <;> try contradiction
  obtain ⟨⟨elig, a⟩, b⟩ := Bool.and_eq_true_iff.mp h |>.imp_left Bool.and_eq_true_iff.mp
  obtain ⟨original, ok⟩ := Bool.and_eq_true_iff.mp elig
  rename_i v _
  have target := eq_of_beq b
  have parsed : Verificatum.Link.artifact (Verificatum.Link.unpackBytes new) = some (after s) := by
    rw [target, Verificatum.Link.unpack_encode, Verificatum.Link.packedRoundTrip]
    cases s <;> rfl
  refine ⟨v, ok, discharge _ _ _, decoded.trans (congrArg some (eq_of_beq original)), parsed, eq_of_beq a, target, (prior s (computed evidence) v).normalized, (nextStage s).normalized, ?_⟩
  funext bs eof i
  exact ((prior s (computed evidence) v).replies bs eof i).trans ((nextStage s).replies bs eof i).symm

end Selective
