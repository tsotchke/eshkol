import Syntax

namespace Verificatum.Link
open Verificatum.Lazy Verificatum.Syntax

def inScope (depth : Nat) : Term → Bool
  | .var i => i < depth
  | .lam b => inScope (depth + 1) b
  | .app f a => inScope depth f && inScope depth a

private theorem weakenScope (t : Term) {n m : Nat} (h : n ≤ m)
    (ok : inScope n t) : inScope m t := by
  induction t generalizing n m with
  | var => simp_all [inScope]; omega
  | lam _ ih => exact ih (Nat.succ_le_succ h) ok
  | app _ _ hf ha =>
    simp only [inScope, Bool.and_eq_true] at *
    exact ⟨hf h ok.1, ha h ok.2⟩

private theorem subScoped (t : Term) (n : Nat) (s : Sub) (ok : inScope n t)
    (fixed : ∀ i, i < n → s i = .var i) : sub s t = t := by
  induction t generalizing n s with
  | var i => exact fixed i (of_decide_eq_true ok)
  | app f a hf ha =>
    simp only [inScope, Bool.and_eq_true] at ok
    simp [sub, hf n s ok.1 fixed, ha n s ok.2 fixed]
  | lam b ih =>
    apply congrArg Term.lam
    apply ih (n+1) (upSub s) ok
    intro i hi
    cases i with
    | zero => rfl
    | succ j => simp [upSub, push, fixed j (by omega), ren]

def link (p q : Term) : Term := .lam (.app q (.app p (.var 0)))

theorem closedLink (hp : inScope 0 p) (hq : inScope 0 q) : inScope 0 (link p q) := by
  simp [link, inScope, weakenScope p (by decide : 0 ≤ 1) hp,
    weakenScope q (by decide : 0 ≤ 1) hq]

theorem composition (hp : inScope 0 p) (hq : inScope 0 q) (x : Term) :
    step (.app (link p q) x) = some (.app q (.app p x)) := by
  simp [link, step, beta, sub, push,
    subScoped p 0 (push x Term.var) hp (by omega), subScoped q 0 (push x Term.var) hq (by omega)]

theorem compositionResult (hp : inScope 0 p) (hq : inScope 0 q) (x result : Term) :
    (∃ k, reference k (.app (link p q) x) = some result) ↔
    (∃ k, reference k (.app q (.app p x)) = some result) := by
  constructor
  · rintro ⟨k, h⟩
    cases k with
    | zero => simp [reference] at h
    | succ k => exact ⟨k, by simpa [reference, composition hp hq x] using h⟩
  · rintro ⟨k, h⟩
    exact ⟨k+1, by simpa [reference, composition hp hq x] using h⟩

theorem linkBits (p q : Term) :
    (wire (link p q)).length = (wire p).length + (wire q).length + 8 := by
  simp [link, wire]; omega

def padding (n : Nat) := (8 - n % 8) % 8

-- The parser reports the exact suffix. Only the bits of its final byte
-- are skipped, even when the caller has additional input in that buffer.
def readFrame (bits : List Char) : Option (Term × List Char) := do
  let (t, rest) ← parse (bits.length + 1) bits
  let k := padding (bits.length - rest.length)
  if k ≤ rest.length then return (t, rest.drop k) else none

theorem framing (t : Term) (pad input : List Char)
    (h : pad.length = padding (wire t).length) :
    readFrame (wire t ++ pad ++ input) = some (t, input) := by
  rw [List.append_assoc]
  have parsed := parse_prefix t (pad ++ input) ((wire t ++ (pad ++ input)).length+1)
    (by simp; omega)
  unfold readFrame
  rw [parsed]
  simp [← h]

-- The standalone linker accepts a single closed artifact.
def artifact (bits : List Char) : Option Term := do
  let (t, []) ← readFrame bits | none
  if inScope 0 t then return t else none

def packedBits (t : Term) := wire t ++ List.replicate (padding (wire t).length) '0'

theorem aligned (t : Term) : (packedBits t).length % 8 = 0 := by
  simp [packedBits, padding]; omega

theorem packedRoundTrip (ht : inScope 0 t) : artifact (packedBits t) = some t := by
  have h := framing t (List.replicate (padding (wire t).length) '0') [] (by simp)
  simp only [List.append_nil] at h
  simp [artifact, packedBits, h, ht]

def byteBits (b : UInt8) : List Char :=
  (List.range 8).map fun i => if b.toNat.testBit (7-i) then '1' else '0'

def unpackBytes (bs : List UInt8) := bs.flatMap byteBits

private def digit (c : Char) := if c = '1' then 1 else 0

private def octet (a b c d e f g h : Char) : UInt8 :=
  UInt8.ofNat (128*digit a + 64*digit b + 32*digit c + 16*digit d +
               8*digit e + 4*digit f + 2*digit g + digit h)

-- The caller supplies the whole aligned bit string, including padding.
private def groupBytes : List Char → List UInt8
  | a :: b :: c :: d :: e :: f :: g :: h :: rest =>
    octet a b c d e f g h :: groupBytes rest
  | _ => []

def encodeBytes (t : Term) := groupBytes (packedBits t)

private def Bit (c : Char) := c = '0' ∨ c = '1'

private theorem eight (a b c d e f g h : Char)
    (ha : Bit a) (hb : Bit b) (hc : Bit c) (hd : Bit d)
    (he : Bit e) (hf : Bit f) (hg : Bit g) (hh : Bit h) :
    byteBits (octet a b c d e f g h) = [a,b,c,d,e,f,g,h] := by
  rcases ha with rfl | rfl <;> rcases hb with rfl | rfl <;>
    rcases hc with rfl | rfl <;> rcases hd with rfl | rfl <;>
    rcases he with rfl | rfl <;> rcases hf with rfl | rfl <;>
    rcases hg with rfl | rfl <;> rcases hh with rfl | rfl <;> rfl

private theorem wireBits (t : Term) : ∀ c ∈ wire t, Bit c := by
  induction t with
  | var i => simp [wire, Bit]; grind
  | lam t ih => simpa [wire, Bit] using ih
  | app f a hf ha => simp_all [wire, Bit]; grind

private theorem ungroup (xs : List Char) (valid : ∀ c ∈ xs, Bit c)
    (alignedSize : xs.length % 8 = 0) : unpackBytes (groupBytes xs) = xs := by
  fun_induction groupBytes xs with
  | case1 a b c d e f g h rest ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at valid
    rcases valid with ⟨ha,hb,hc,hd,he,hf,hg,hh,hr⟩
    have len : rest.length % 8 = 0 := by simp_all [List.length_cons]; omega
    rw [show unpackBytes (octet a b c d e f g h :: groupBytes rest) =
      byteBits (octet a b c d e f g h) ++ unpackBytes (groupBytes rest) from rfl,
      eight _ _ _ _ _ _ _ _ ha hb hc hd he hf hg hh, ih hr len]
    rfl
  | case2 xs short =>
    match xs with
    | [] => rfl
    | [_] | [_,_] | [_,_,_] | [_,_,_,_] | [_,_,_,_,_]
    | [_,_,_,_,_,_] | [_,_,_,_,_,_,_] => simp at alignedSize
    | a::b::c::d::e::f::g::h::rest => exact False.elim (short a b c d e f g h rest rfl)

theorem unpack_encode (t : Term) : unpackBytes (encodeBytes t) = packedBits t := by
  apply ungroup _ _ (aligned t)
  intro c hc
  simp only [packedBits, List.mem_append] at hc
  rcases hc with inside | pad
  · exact wireBits t c inside
  · exact Or.inl (List.eq_of_mem_replicate pad)

theorem byteFraming (t : Term) (input : List UInt8) :
    readFrame (unpackBytes (encodeBytes t ++ input)) = some (t, unpackBytes input) := by
  rw [show unpackBytes (encodeBytes t ++ input) =
      unpackBytes (encodeBytes t) ++ unpackBytes input from List.flatMap_append,
      unpack_encode]
  exact framing t _ _ (by simp)

theorem standalone (t : Term) (pad : List Char)
    (h : pad.length = padding (wire t).length) (ht : inScope 0 t) :
    artifact (wire t ++ pad) = some t := by
  have ok := framing t pad [] h
  simp only [List.append_nil] at ok
  simp [artifact, ok, ht]

theorem rejectTrailing (t : Term) (pad : List Char) (h : pad.length = padding (wire t).length)
    (b : Char) (input : List Char) : artifact (wire t ++ pad ++ b :: input) = none := by
  unfold artifact
  rw [framing t pad (b :: input) h]
  rfl

def linkBytes (first second : List UInt8) : Option (List UInt8) := do
  let p ← artifact (unpackBytes first)
  let q ← artifact (unpackBytes second)
  return encodeBytes (link p q)

theorem linkBytes_correct (hp : inScope 0 p) (hq : inScope 0 q) :
    linkBytes (encodeBytes p) (encodeBytes q) = some (encodeBytes (link p q)) := by
  simp [linkBytes, unpack_encode, packedRoundTrip hp, packedRoundTrip hq]

end Verificatum.Link
