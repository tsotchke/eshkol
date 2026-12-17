import Eager

namespace StreamRealizers
open Verificatum.Lazy StreamCore StreamLink DelayedStream Residual Verificatum.Link
set_option maxRecDepth 32000

-- These are object-language abstractions. The callback occupies index 1
-- when the stream is bound; each adapter and stage is already closed.
def wireLift (stage : Term) : Term := .lam (.lam
  (.app Code.packWire (.app (.app stage (.var 1)) (.app Code.unpackWire (.var 0)))))
def Map : Term := wireLift Code.streamMap
def Through : Term := wireLift Code.through
def Compose : Term := .lam (.lam (.lam (.app (.var 2) (.app (.var 1) (.var 0)))))

theorem mapClosed : inScope 0 Map := by rfl
theorem throughClosed : inScope 0 Through := by rfl
theorem composeClosed : inScope 0 Compose := by rfl

-- Packing application is a convenience for launching a closed term in uni.
-- It performs neither callback evaluation nor higher-order specialization.
def applyFiles (operator operand : List UInt8) : Option (List UInt8) := do
  let f ← artifact (unpackBytes operator)
  let x ← artifact (unpackBytes operand)
  return encodeBytes (.app f x)

theorem applyFiles_correct (hf : inScope 0 f) (hx : inScope 0 x) :
    applyFiles (encodeBytes f) (encodeBytes x) = some (encodeBytes (.app f x)) := by
  simp [applyFiles,unpack_encode,packedRoundTrip hf,packedRoundTrip hx]

private theorem liftI (A : Spec) (t out : Cut)
    (stageOk : ∀ env, (A ⟹ stream true t ⟹ stream true out) (.code stage env)) :
    (A ⟹ stream false t ⟹ stream false out) (.code (wireLift stage) env) := by
  apply fnI; intro cb hc; apply fnI; intro input hi
  exact appE (pack out Recursive.root) (appE (appE (stageOk _) (varI rfl hc))
    (appE (unpack t Recursive.root) (varI rfl hi)))

theorem mapOperator (f : UInt8 → UInt8) (t : Cut) :
    (mapper f ⟹ stream false t ⟹ stream false (mapCut f t)) (.code Map env) :=
  liftI _ _ _ (fun _ => mapped f t Recursive.root)

theorem throughOperator (p : UInt8 → Bool) (t : Cut) :
    (predicate p ⟹ stream false t ⟹ stream false (throughCut p t)) (.code Through env) :=
  liftI _ _ _ (fun _ => filtered p t Recursive.root)

-- The function is arbitrary. A separate hypothesis supplies code realizing
-- it on every represented octet. Closedness concerns the portable artifact.
theorem map_realizes (f : UInt8 → UInt8) (cb : Term) (closed : inScope 0 cb)
    (ok : ∀ env, mapper f (.code cb env)) :
    inScope 0 (.app Map cb) ∧ Eager.Correspondence (mapCut f) (.app Map cb) :=
  ⟨Bool.and_eq_true_iff.mpr ⟨mapClosed,closed⟩,
    Eager.correspondence (fun t e => appE (mapOperator f t) (ok e))⟩

theorem through_realizes (p : UInt8 → Bool) (cb : Term) (closed : inScope 0 cb)
    (ok : ∀ env, predicate p (.code cb env)) :
    inScope 0 (.app Through cb) ∧ Eager.Correspondence (throughCut p) (.app Through cb) :=
  ⟨Bool.and_eq_true_iff.mpr ⟨throughClosed,closed⟩,
    Eager.correspondence (fun t e => appE (throughOperator p t) (ok e))⟩

-- The same application works from separately delivered files. Their decoder
-- premises also admit noncanonical final padding accepted by the framing ABI.
theorem apply_map_file (f : UInt8 → UInt8) (opFile cbFile : List UInt8)
    (opRead : artifact (unpackBytes opFile) = some Map)
    (cbRead : artifact (unpackBytes cbFile) = some cb) (closed : inScope 0 cb)
    (ok : ∀ e, mapper f (.code cb e)) :
    applyFiles opFile cbFile = some (encodeBytes (.app Map cb)) ∧
    Eager.Correspondence (mapCut f) (.app Map cb) :=
  ⟨by simp [applyFiles, opRead, cbRead], (map_realizes f cb closed ok).2⟩

theorem composeOperator (A B D : Spec) :
    ((B ⟹ D) ⟹ (A ⟹ B) ⟹ A ⟹ D) (.code Compose env) := by
  apply fnI; intro g hg; apply fnI; intro f hf; apply fnI; intro x hx
  exact appE (varI rfl hg) (appE (varI rfl hf) (varI rfl hx))

theorem composeCallback (f g : UInt8 → UInt8)
    (hf : ∀ e, mapper f (.code pf e)) (hg : ∀ e, mapper g (.code pg e)) :
    mapper (g ∘ f) (.code (.app (.app Compose pg) pf) e) := by
  intro b
  exact appE (appE (composeOperator _ _ _) (hg e (f b))) (hf e b)

private theorem map_map (f g : UInt8 → UInt8) (t : Cut) :
    mapCut g (mapCut f t) = mapCut (g ∘ f) t := by
  induction t <;> simp [mapCut, *]

-- One map over the composite callback and a link of two mapped artifacts
-- implement the same operation, including open-prefix demand and completion.
theorem map_composition (f g : UInt8 → UInt8)
    (hf : ∀ e, mapper f (.code pf e)) (hg : ∀ e, mapper g (.code pg e)) :
    observation (.app Map (.app (.app Compose pg) pf)) =
    observation (link (.app Map pf) (.app Map pg)) := by
  have one := Eager.correspondence (fun t _ => appE (mapOperator (g ∘ f) t) (composeCallback f g hf hg))
  have two := Eager.correspondence (f:=mapCut (g ∘ f)) (term:=link (.app Map pf) (.app Map pg))
    (fun t _ => by
      rw [←map_map f g]
      exact linkI (fun e => appE (mapOperator f t) (hf e))
        (fun e => appE (mapOperator g (mapCut f t)) (hg e)))
  exact one.probe.trans two.probe.symm

namespace Providers
def identity : Term := .lam (.var 0)
def flipHigh : Term := .lam (.app (.app Code.pair
  (.app (.app (.app Code.car (.var 0)) Code.no) Code.yes)) (.app Code.cdr (.var 0)))
def lowHalf := Code.car

def flip (b : UInt8) := b ^^^ 128
def low (b : UInt8) := !(b.toNat.testBit 7)

-- The small finite check here is only about the mathematical octet encoding.
-- No program executions or finite stream tests are premises of map_realizes.
private theorem layoutAll : ∀ n : Fin 256,
    digits n.val.toUInt8 = low n.val.toUInt8 :: (digits n.val.toUInt8).tail ∧
    digits (flip n.val.toUInt8) = (!(low n.val.toUInt8)) :: (digits n.val.toUInt8).tail := by decide

private theorem layout (b : UInt8) :
    digits b = low b :: (digits b).tail ∧ digits (flip b) = (!(low b)) :: (digits b).tail := by
  simpa using layoutAll ⟨b.toNat,b.toNat_lt⟩

theorem idOK : mapper id (.code identity env) := by
  intro b; apply fnI; intro x hx; exact varI rfl hx

private theorem fields (h : byteR b c) : cell (flag (low b)) (bits (digits b).tail) c := by
  change bits (digits b) c at h
  exact (congrArg (fun ds => (bits ds) c) (layout b).1).mp h

theorem lowOK : predicate low (.code lowHalf env) := by
  intro b; apply fnI; intro x hx
  apply appE (selectCell (varI rfl (fields hx)))
  apply fnI; intro h hh; apply fnI; intro _ _; exact varI rfl hh

theorem flipOK : mapper flip (.code flipHigh env) := by
  intro b; apply fnI; intro x hx
  change bits (digits (flip b)) _
  rw [(layout b).2]
  have head := appE (carI (flag (low b)) (bits (digits b).tail))
    (varI (e:=x::env) (i:=0) rfl (fields hx))
  have flipped : flag (!(low b)) (.code (.app (.app (.app Code.car (.var 0)) Code.no) Code.yes) (x::env)) := by
    cases h : low b with
    | true => rw [h] at head; exact branchTrue head noI
    | false => rw [h] at head; exact branchFalse head yesI
  exact appE (appE (pairI _ _) flipped) (appE (cdrI _ _) (varI rfl (fields hx)))

def zero : Term := .lam (Code.byte 0)
theorem zeroOK : mapper (fun _ => 0) (.code zero env) := by
  intro x; apply fnI; intro _ _
  change byteR (0 : UInt8) (.code (Code.byte 0) _)
  repeat first | apply appE (appE (pairI _ _) _) | exact yesI | exact noI

private def deltaBody : Term := .app (.var 0) (.var 0)
private def delta := Term.lam deltaBody
def diverge : Term := .lam (.app delta delta)

-- Both sides of this application evaluate to the self-applying abstraction.
-- Any proposed head derivation would contain a smaller one in the same class.
private inductive Spins : C → Prop where
  | call (hf : Wh (.code f e) (.fn deltaBody d))
      (hx : Wh (.code x e) (.fn deltaBody u)) : Spins (.code (.app f x) e)

private theorem noHead (run : Wh c v) : Spins c → False := by
  induction run with
  | tag | lam | var => intro h; cases h
  | appNeutral hf _ =>
    intro h; cases h with | call hf' _ => cases hf.unique hf'
  | appFn hf _ _ ih =>
    intro h; cases h with
    | call hf' hx =>
      cases hf.unique hf'
      exact ih (.call (.var rfl hx) (.var rfl hx))

private theorem bitsHead (bs : List Bool) (ok : bits bs c) : ∃ v, Wh c v := by
  cases bs with
  | nil => obtain ⟨_,h⟩ := ok; exact ⟨_,h⟩
  | cons => obtain ⟨_,_,_,h,_⟩ := ok; exact ⟨_,h⟩

theorem diverge_rejected (f : UInt8 → UInt8) (env : List C) :
    ¬ mapper f (.code diverge env) := by
  intro purported
  obtain ⟨_,_,fn,applyCallback⟩ := purported 0
  cases fn.unique Wh.lam
  have input : byteR 0 (wireByte 0) := wireBitsI (Verificatum.Link.byteBits 0)
  obtain ⟨_,wh⟩ := bitsHead _ (applyCallback _ input)
  exact noHead wh (.call .lam .lam)

end Providers

end StreamRealizers
