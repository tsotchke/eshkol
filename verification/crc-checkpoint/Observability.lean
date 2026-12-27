import Init

namespace CRCCheckpoint

abbrev Byte := BitVec 8

/-- All inputs have the same linear part. The byte offset may be arbitrary. -/
structure System (n : Nat) where
  A : BitVec n → BitVec n
  C : BitVec n → Bool
  offset : Byte → BitVec n
  bias : Bool
  linearA : ∀ x y, A (x ^^^ y) = A x ^^^ A y
  linearC : ∀ x y, C (x ^^^ y) = (C x ^^ C y)

namespace System
variable {n : Nat} (m : System n)

def step (s : BitVec n) (b : Byte) := m.A s ^^^ m.offset b
def eof (s : BitVec n) := m.C s ^^ m.bias
def run (s : BitVec n) (w : List Byte) := w.foldl m.step s
def power (k : Nat) (v : BitVec n) : BitVec n := Nat.rec v (fun _ x => m.A x) k
def row (k : Nat) (v : BitVec n) := m.C (m.power k v)

private theorem cancelOffset (x y c : BitVec n) :
    (x ^^^ c) ^^^ (y ^^^ c) = x ^^^ y := by
  rw [BitVec.xor_assoc, ← BitVec.xor_assoc c y c, BitVec.xor_comm c y,
      BitVec.xor_assoc y c c, BitVec.xor_self, BitVec.xor_zero]

private theorem power_succ (k : Nat) (v : BitVec n) :
    m.power (k+1) v = m.power k (m.A v) := by
  induction k with
  | zero => rfl
  | succ k ih => exact congrArg m.A ih

theorem run_difference (w : List Byte) (s t : BitVec n) :
    m.run s w ^^^ m.run t w = m.power w.length (s ^^^ t) := by
  induction w generalizing s t with
  | nil => rfl
  | cons b w ih =>
    change m.run (m.step s b) w ^^^ m.run (m.step t b) w = _
    rw [ih, step, step, cancelOffset, ← m.linearA, List.length_cons, power_succ]

theorem output_difference (w : List Byte) (s t : BitVec n) :
    (m.eof (m.run s w) ^^ m.eof (m.run t w)) = m.row w.length (s ^^^ t) := by
  unfold row
  rw [← run_difference, m.linearC]
  unfold eof
  cases m.C (m.run s w) <;> cases m.C (m.run t w) <;> cases m.bias <;> rfl

def Equivalent (B : Nat) (s t : BitVec n) :=
  ∀ w : List Byte, w.length ≤ B → m.eof (m.run s w) = m.eof (m.run t w)

private theorem xor_false (p q : Bool) : (p ^^ q) = false ↔ p = q := by
  cases p <;> cases q <;> decide

theorem equivalent_iff_kernel (B : Nat) (s t : BitVec n) :
    m.Equivalent B s t ↔ ∀ k ≤ B, m.row k (s ^^^ t) = false := by
  constructor
  · intro h k hk
    let w := List.replicate k (0 : Byte)
    have len : w.length = k := List.length_replicate
    rw [← len, ← output_difference, xor_false]
    exact h w (len ▸ hk)
  · intro h w hw
    exact (xor_false _ _).mp ((m.output_difference w s t).trans (h _ hw))

def probe (s : BitVec n) (k : Nat) := m.eof (m.run s (List.replicate k 0))
def checkpoint (B : Nat) (s : BitVec n) := fun k : Fin (B+1) => m.probe s k.val
def advance (B : Nat) (q : Fin (B+2) → Bool) (b : Byte) (k : Fin (B+1)) :=
  q k.succ ^^ (m.probe (m.step 0 b) k.val ^^ m.probe (m.step 0 0) k.val)

theorem eof_checkpoint (B : Nat) (s : BitVec n) : m.checkpoint B s 0 = m.eof s := rfl

private theorem probe_difference (s t : BitVec n) (k : Nat) :
    (m.probe s k ^^ m.probe t k) = m.row k (s ^^^ t) := by
  simpa [probe] using m.output_difference (List.replicate k 0) s t

theorem equivalent_iff_checkpoint (B : Nat) (s t : BitVec n) :
    m.Equivalent B s t ↔ m.checkpoint B s = m.checkpoint B t := by
  rw [equivalent_iff_kernel]
  constructor
  · intro h
    funext k
    apply (xor_false _ _).mp
    exact (m.probe_difference s t k).trans (h k (by omega))
  · intro h k hk
    rw [← probe_difference, xor_false]
    exact congrFun h ⟨k, by omega⟩

theorem advance_checkpoint (B : Nat) (s : BitVec n) (b : Byte) :
    m.advance B (m.checkpoint (B+1) s) b = m.checkpoint B (m.step s b) := by
  funext k
  have d : (m.step s b ^^^ m.step s 0) = (m.step 0 b ^^^ m.step 0 0) := by
    unfold step
    rw [BitVec.xor_comm (m.A s), BitVec.xor_comm (m.A s),
        BitVec.xor_comm (m.A 0), BitVec.xor_comm (m.A 0), cancelOffset, cancelOffset]
  have h := (m.probe_difference (m.step s b) (m.step s 0) k).trans
    ((congrArg (m.row k) d).trans (m.probe_difference (m.step 0 b) (m.step 0 0) k).symm)
  have zeroFirst : m.probe s k.succ.val = m.probe (m.step s 0) k.val := by
    simp [probe, run, List.replicate_succ]
  unfold advance checkpoint
  rw [zeroFirst, ← h]
  cases m.probe (m.step s 0) k.val <;> cases m.probe (m.step s b) k.val <;> rfl

/-- Coordinates of a basis of the observation image. Every r-bit coordinate
    is realized, and the coordinates distinguish exactly the image points. -/
structure ImageCoordinates (B r : Nat) where
  coord : BitVec n → Fin (2^r)
  representative : Fin (2^r) → BitVec n
  onto : ∀ i, coord (representative i) = i
  exactImage : ∀ s t, coord s = coord t ↔ m.checkpoint B s = m.checkpoint B t

theorem reconstruct (basis : m.ImageCoordinates B r) (s : BitVec n) :
    m.Equivalent B (basis.representative (basis.coord s)) s := by
  apply (m.equivalent_iff_checkpoint ..).mpr
  exact (basis.exactImage _ _).mp (basis.onto _)

theorem fixed_width_minimum {B r w : Nat} (basis : m.ImageCoordinates B r)
    (history : BitVec n → List Byte) (initial : BitVec n)
    (reachable : ∀ s, m.run initial (history s) = s)
    (encode : List Byte → Fin (2^w))
    (sound : ∀ u v, encode u = encode v →
      m.Equivalent B (m.run initial u) (m.run initial v)) : r ≤ w := by
  let f := fun i => encode (history (basis.representative i))
  have inj : ∀ i j, f i = f j → i = j := by
    intro i j h
    have he := sound _ _ h
    rw [reachable, reachable, equivalent_iff_checkpoint] at he
    simpa [basis.onto] using (basis.exactImage _ _).mpr he
  have nd : ((List.finRange (2^r)).map f).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange _).imp (fun h eq => h (inj _ _ eq)))
  have count := nd.length_le_of_subset (l₂ := List.finRange (2^w)) (fun _ _ => List.mem_finRange _)
  simp at count
  exact Nat.le_of_not_gt (fun h => (Nat.not_lt_of_ge count) (Nat.pow_lt_pow_right (by decide) h))

end System
end CRCCheckpoint

namespace CRCCheckpoint.IEEE
abbrev Word := BitVec 32

def feedback (x : Word) : Word := if x.getLsbD 0 then 0xedb88320 else 0
def tick (x : Word) : Word := (x >>> 1) ^^^ feedback x

private theorem tick_linear (x y : Word) : tick (x ^^^ y) = tick x ^^^ tick y := by
  have shift : ((x ^^^ y) >>> 1) = (x >>> 1) ^^^ (y >>> 1) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp [BitVec.getLsbD_ushiftRight]
  have fb : feedback (x ^^^ y) = feedback x ^^^ feedback y := by
    unfold feedback
    simp only [BitVec.getLsbD_xor]
    cases x.getLsbD 0 <;> cases y.getLsbD 0 <;> rfl
  unfold tick
  rw [shift, fb]
  ac_rfl

def ticks : Nat → Word → Word
  | 0, x => x
  | k+1, x => tick (ticks k x)

theorem ticks_linear (k : Nat) (x y : Word) :
    ticks k (x ^^^ y) = ticks k x ^^^ ticks k y := by
  induction k with
  | zero => rfl
  | succ k ih => exact (congrArg tick ih).trans (tick_linear _ _)

/-- Raw (pre-final-complement) register, initialized to all ones. -/
def crc : System 32 where
  A := ticks 8
  C x := x.getLsbD 0
  offset b := ticks 8 (b.setWidth 32)
  bias := true
  linearA := ticks_linear 8
  linearC _ _ := BitVec.getLsbD_xor

theorem byte_recurrence (x : Word) (b : Byte) :
    crc.step x b = ticks 8 (x ^^^ b.setWidth 32) := (ticks_linear 8 _ _).symm

def initial : Word := 0xffffffff
def leftHistory := crc.run initial [0, 0, 0, 0]
def rightHistory := crc.run initial [0x6e, 0x2b, 0xac, 0xd8]

set_option maxRecDepth 8192 in
theorem same_at_seven : crc.Equivalent 7 leftHistory rightHistory := by
  apply (crc.equivalent_iff_checkpoint ..).mpr
  funext k
  exact (by decide : ∀ i : Fin 8, crc.checkpoint 7 leftHistory i =
    crc.checkpoint 7 rightHistory i) k

set_option maxRecDepth 8192 in
theorem separated_at_eight : ¬ crc.Equivalent 8 leftHistory rightHistory := by
  intro equiv
  have h := equiv (List.replicate 8 0) (by decide)
  exact (by decide : crc.probe leftHistory 8 ≠ crc.probe rightHistory 8) h

/-- Little-endian four-byte histories. Each certificate item makes exactly one
    coordinate differ from the all-zero history, in least-significant order. -/
def historyWord (w : Word) : List Byte :=
  [w.setWidth 8, (w >>> 8).setWidth 8, (w >>> 16).setWidth 8, (w >>> 24).setWidth 8]

private def registerInverse : List Word :=
  [0xdb710641, 0x6d930ac3, 0xdb261586, 0x6d3d2d4d,
   0xda7a5a9a, 0x6f85b375, 0xdf0b66ea, 0x6567cb95,
   0xcacf972a, 0x4eee2815, 0x9ddc502a, 0xe0c9a615,
   0x1ae24a6b, 0x35c494d6, 0x6b8929ac, 0xd7125358,
   0x7555a0f1, 0xeaab41e2, 0x0e278585, 0x1c4f0b0a,
   0x389e1614, 0x713c2c28, 0xe2785850, 0x1f81b6e1,
   0x3f036dc2, 0x7e06db84, 0xfc0db708, 0x236a6851,
   0x46d4d0a2, 0x8da9a144, 0xc02244c9, 0x5b358fd3]

private def futureInverse : List Word :=
  [0xa284e4de, 0x411148fd, 0xb7b67975, 0x0b254e7e,
   0x5c15bb11, 0x0455f165, 0x8ed77086, 0xcb1b9b43,
   0xd8ac2b6e, 0xa100b4a8, 0x73a3327f, 0xdda01859,
   0x0fe074b1, 0xe08d8549, 0x586c570a, 0x041b1b3d,
   0x62b9cc58, 0x64d1875c, 0xba2f9c19, 0xffaa1cf4,
   0xa57684d9, 0x7c31b227, 0x4fd97410, 0xa402a67d,
   0xd3621066, 0xb4e49d67, 0x4da7b422, 0x15d57a60,
   0x0f57295d, 0x57d06949, 0xb8dc6c74, 0x61c97b37]

private noncomputable def futureBits : Nat → Word → Word
  | 0, _ => 0
  | k+1, x => (if crc.eof x then 1 else 0) ||| (futureBits k (crc.step x 0) <<< 1)

private theorem futureBit_is_probe (x : Word) (h i : Nat) (hi : i < h) (fits : i < 32) :
    (futureBits h x).getLsbD i = crc.probe x i := by
  induction h generalizing x i with
  | zero => omega
  | succ h ih =>
    cases i with
    | zero =>
      unfold futureBits
      cases e : crc.eof x <;>
        simp [System.probe, System.run, e]
    | succ i =>
      have ih' := ih (crc.step x 0) i (by omega) (by omega)
      unfold futureBits
      cases e : crc.eof x <;>
        simp [fits, System.probe, System.run, List.replicate_succ] <;>
        simpa [System.probe, System.run, BitVec.getLsbD_eq_getElem (by omega : i < 32)] using ih'

private def checkUnits (answer : Word → Word) (histories : List Word) : Bool :=
  histories.length == 32 && histories.zipIdx.all (fun (h, i) =>
    (answer h ^^^ answer 0) == (1#32 <<< i))

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem register_units : checkUnits (fun w => crc.run initial (historyWord w)) registerInverse = true := by
  decide

set_option maxRecDepth 16384 in
set_option maxHeartbeats 8000000 in
theorem future_units : checkUnits (fun w => futureBits 32 (crc.run initial (historyWord w))) futureInverse = true := by
  decide

/-! ### The exact checkpoint width

`future_units` supplies 32 four-byte histories, each changing exactly one of
the first 32 zero-suffix answers. The state after a four-byte history is affine
in the history word, so every pattern of those answers is realized by a
history. That gives `2 ^ min (B+1) 32` histories no sound checkpoint may
merge; the answers themselves, or the register, give an encoder of that width. -/

/-- The state after the four-byte little-endian history `w`. -/
def reach (w : Word) : Word := crc.run initial (historyWord w)

private theorem xor3_self (x : Word) : x ^^^ x ^^^ x = x := by
  rw [BitVec.xor_self, BitVec.zero_xor]

private theorem step_xor3 (x y z : Word) (p q r : Byte) :
    crc.step (x ^^^ y ^^^ z) (p ^^^ q ^^^ r) =
      crc.step x p ^^^ crc.step y q ^^^ crc.step z r := by
  have widen : (p ^^^ q ^^^ r).setWidth 32 =
      (p.setWidth 32 ^^^ q.setWidth 32 ^^^ r.setWidth 32 : Word) := by
    apply BitVec.eq_of_getLsbD_eq
    intro i _
    simp [BitVec.getLsbD_setWidth]
  rw [byte_recurrence, byte_recurrence, byte_recurrence, byte_recurrence,
      ← ticks_linear, ← ticks_linear, widen]
  congr 1
  ac_rfl

private theorem run4_xor3 (x y z : Word) (p0 p1 p2 p3 q0 q1 q2 q3 r0 r1 r2 r3 : Byte) :
    crc.run (x ^^^ y ^^^ z) [p0 ^^^ q0 ^^^ r0, p1 ^^^ q1 ^^^ r1, p2 ^^^ q2 ^^^ r2, p3 ^^^ q3 ^^^ r3] =
      crc.run x [p0, p1, p2, p3] ^^^ crc.run y [q0, q1, q2, q3] ^^^ crc.run z [r0, r1, r2, r3] := by
  simp only [System.run, List.foldl]
  rw [step_xor3, step_xor3, step_xor3, step_xor3]

private theorem byte_xor3 (a b : Word) (k : Nat) :
    (((a ^^^ b) >>> k).setWidth 8 : Byte) =
      (a >>> k).setWidth 8 ^^^ (b >>> k).setWidth 8 ^^^ ((0 : Word) >>> k).setWidth 8 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp [BitVec.getLsbD_setWidth, BitVec.getLsbD_ushiftRight, Bool.and_xor_distrib_left]

/-- The reached state is affine in the history word. -/
theorem reach_xor (a b : Word) : reach (a ^^^ b) = reach a ^^^ reach b ^^^ reach 0 := by
  have h0 : (((a ^^^ b).setWidth 8 : Byte)) =
      a.setWidth 8 ^^^ b.setWidth 8 ^^^ (0 : Word).setWidth 8 := by
    simp
  have h := run4_xor3 initial initial initial
    (a.setWidth 8) ((a >>> 8).setWidth 8) ((a >>> 16).setWidth 8) ((a >>> 24).setWidth 8)
    (b.setWidth 8) ((b >>> 8).setWidth 8) ((b >>> 16).setWidth 8) ((b >>> 24).setWidth 8)
    ((0 : Word).setWidth 8) (((0 : Word) >>> 8).setWidth 8) (((0 : Word) >>> 16).setWidth 8)
    (((0 : Word) >>> 24).setWidth 8)
  rw [xor3_self, ← h0, ← byte_xor3, ← byte_xor3, ← byte_xor3] at h
  exact h

/-- The change in the answer to `k` zero octets, against the all-zero history. -/
def shift (w : Word) (k : Nat) : Bool := crc.probe (reach w) k ^^ crc.probe (reach 0) k

private theorem power_xor (k : Nat) (x y : Word) :
    crc.power k (x ^^^ y) = crc.power k x ^^^ crc.power k y := by
  induction k with
  | zero => rfl
  | succ k ih => exact (congrArg crc.A ih).trans (crc.linearA _ _)

private theorem shift_row (w : Word) (k : Nat) : shift w k = crc.row k (reach w ^^^ reach 0) :=
  crc.probe_difference _ _ k

theorem shift_xor (a b : Word) (k : Nat) : shift (a ^^^ b) k = (shift a k ^^ shift b k) := by
  have e : reach (a ^^^ b) ^^^ reach 0 = (reach a ^^^ reach 0) ^^^ (reach b ^^^ reach 0) := by
    rw [reach_xor]
    generalize reach a = x
    generalize reach b = y
    generalize reach 0 = z
    have left : x ^^^ y ^^^ z ^^^ z = x ^^^ y ^^^ (z ^^^ z) := by ac_rfl
    have right : (x ^^^ z) ^^^ (y ^^^ z) = x ^^^ y ^^^ (z ^^^ z) := by ac_rfl
    rw [left, right]
  rw [shift_row, shift_row, shift_row, e]
  unfold System.row
  rw [power_xor, crc.linearC]

theorem shift_zero (k : Nat) : shift 0 k = false := by
  unfold shift
  cases crc.probe (reach 0) k <;> rfl

private theorem all_zipIdx {α : Type} (p : α × Nat → Bool) :
    ∀ (l : List α) (n : Nat), (l.zipIdx n).all p = true →
      ∀ i (h : i < l.length), p (l[i], n + i) = true
  | [], _, _, i, h => absurd h (Nat.not_lt_zero i)
  | a :: l, n, hall, i, h => by
    simp only [List.zipIdx_cons, List.all_cons, Bool.and_eq_true] at hall
    cases i with
    | zero => simpa using hall.1
    | succ i =>
      have next := all_zipIdx p l (n + 1) hall.2 i (by simpa using h)
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using next

/-- History `i` of the certificate changes answer `k` exactly when `k = i`. -/
theorem future_unit (i k : Nat) (hi : i < 32) (hk : k < 32) :
    shift (futureInverse.getD i 0) k = decide (k = i) := by
  have cert := future_units
  unfold checkUnits at cert
  have parts := Bool.and_eq_true_iff.mp cert
  have len : futureInverse.length = 32 := by simpa using parts.1
  have item := all_zipIdx _ futureInverse 0 parts.2 i (len ▸ hi)
  have word : futureBits 32 (reach futureInverse[i]) ^^^ futureBits 32 (reach 0) =
      1#32 <<< (0 + i) := eq_of_beq item
  rw [Nat.zero_add] at word
  have bit := congrArg (fun x : Word => x.getLsbD k) word
  simp only [BitVec.getLsbD_xor] at bit
  rw [futureBit_is_probe _ 32 k hk hk, futureBit_is_probe _ 32 k hk hk] at bit
  have get : futureInverse.getD i 0 = futureInverse[i] := by
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (len ▸ hi)]
    rfl
  unfold shift
  rw [get, bit]
  by_cases e : k = i
  · subst e; simp [hk]
  · simp [hk, e]
    intro _ z
    omega

/-- The history word selecting certificate items by the bits of `c`. -/
def select (c : Word) : Nat → Word
  | 0 => 0
  | k+1 => select c k ^^^ (if c.getLsbD k then futureInverse.getD k 0 else 0)

theorem select_shift (c : Word) (n k : Nat) (hn : n ≤ 32) (hk : k < 32) :
    shift (select c n) k = (decide (k < n) && c.getLsbD k) := by
  induction n with
  | zero =>
    rw [select, shift_zero]
    simp
  | succ n ih =>
    have step : shift (if c.getLsbD n then futureInverse.getD n 0 else 0) k =
        (c.getLsbD n && decide (k = n)) := by
      cases c.getLsbD n
      · simp only [Bool.false_eq_true, ↓reduceIte, Bool.false_and]
        exact shift_zero k
      · simp only [↓reduceIte, Bool.true_and]
        exact future_unit n k (by omega) hk
    rw [select, shift_xor, ih (by omega), step]
    by_cases e : k = n
    · subst e; simp
    · have : (k < n + 1) = (k < n) := by apply propext; omega
      simp [e, this]

/-- Every pattern of the first 32 answers is realized by a four-byte history. -/
theorem realized (c : Word) (k : Nat) (hk : k < 32) :
    crc.probe (reach (select c 32)) k = (c.getLsbD k ^^ crc.probe (reach 0) k) := by
  have h := select_shift c 32 k (Nat.le_refl _) hk
  unfold shift at h
  simp [hk] at h
  cases a : crc.probe (reach (select c 32)) k <;> cases b : crc.probe (reach 0) k <;>
    cases d : c.getLsbD k <;> simp_all

private theorem count_le {r w : Nat} (f : Fin (2^r) → Fin (2^w)) (inj : ∀ i j, f i = f j → i = j) :
    r ≤ w := by
  have nd : ((List.finRange (2^r)).map f).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange _).imp (fun h eq => h (inj _ _ eq)))
  have count := nd.length_le_of_subset (l₂ := List.finRange (2^w)) (fun _ _ => List.mem_finRange _)
  simp at count
  exact Nat.le_of_not_gt (fun h => (Nat.not_lt_of_ge count) (Nat.pow_lt_pow_right (by decide) h))

/-- No always-correct fixed-width checkpoint is narrower than `min (B+1) 32` bits. -/
theorem width_lower (B w : Nat) (encode : List Byte → Fin (2^w))
    (sound : ∀ u v, encode u = encode v →
      crc.Equivalent B (crc.run initial u) (crc.run initial v)) : min (B+1) 32 ≤ w := by
  apply count_le (fun i : Fin (2 ^ min (B+1) 32) =>
    encode (historyWord (select (BitVec.ofNat 32 i.val) 32)))
  intro i j same
  have equiv := (crc.equivalent_iff_checkpoint ..).mp (sound _ _ same)
  apply Fin.ext
  apply Nat.eq_of_testBit_eq
  intro k
  by_cases hk : k < min (B+1) 32
  · have at_k := congrFun equiv ⟨k, by omega⟩
    change crc.probe (reach _) k = crc.probe (reach _) k at at_k
    rw [realized _ k (by omega), realized _ k (by omega)] at at_k
    have bits : (BitVec.ofNat 32 i.val).getLsbD k = (BitVec.ofNat 32 j.val).getLsbD k := by
      cases a : (BitVec.ofNat 32 i.val).getLsbD k <;> cases b : (BitVec.ofNat 32 j.val).getLsbD k <;>
        cases c : crc.probe (reach 0) k <;> simp_all
    have bit : ∀ x : Nat, (BitVec.ofNat 32 x).getLsbD k = x.testBit k := by
      intro x
      rw [BitVec.getLsbD_ofNat]
      simp [show k < 32 by omega]
    rw [bit, bit] at bits
    exact bits
  · have small : ∀ x : Fin (2 ^ min (B+1) 32), x.val.testBit k = false := fun x =>
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.isLt (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [small, small]

private def pack : Nat → (Nat → Bool) → Nat
  | 0, _ => 0
  | n+1, g => (if g 0 then 1 else 0) + 2 * pack n (fun k => g (k+1))

private theorem pack_lt : ∀ (n : Nat) (g : Nat → Bool), pack n g < 2 ^ n
  | 0, _ => by simp [pack]
  | n+1, g => by
    have ih := pack_lt n (fun k => g (k+1))
    rw [pack, Nat.pow_succ]
    cases g 0 <;> simp <;> omega

private theorem pack_inj : ∀ (n : Nat) (g h : Nat → Bool), pack n g = pack n h →
    ∀ k, k < n → g k = h k
  | 0, _, _, _, k, hk => absurd hk (Nat.not_lt_zero k)
  | n+1, g, h, eq, k, hk => by
    rw [pack, pack] at eq
    have parts : g 0 = h 0 ∧ pack n (fun k => g (k+1)) = pack n (fun k => h (k+1)) := by
      cases a : g 0 <;> cases b : h 0 <;> simp [a, b] at eq ⊢ <;> omega
    cases k with
    | zero => exact parts.1
    | succ k => exact pack_inj n _ _ parts.2 k (by omega)

/-- A sound checkpoint of exactly `min (B+1) 32` bits exists. -/
theorem width_attained (B : Nat) : ∃ encode : List Byte → Fin (2 ^ min (B+1) 32),
    ∀ u v, encode u = encode v → crc.Equivalent B (crc.run initial u) (crc.run initial v) := by
  by_cases small : B + 1 ≤ 32
  · rw [Nat.min_eq_left small]
    refine ⟨fun u => ⟨pack (B+1) (crc.probe (crc.run initial u)), pack_lt _ _⟩, ?_⟩
    intro u v same
    apply (crc.equivalent_iff_checkpoint ..).mpr
    funext k
    exact pack_inj _ _ _ (congrArg Fin.val same) k.val k.isLt
  · rw [Nat.min_eq_right (by omega)]
    refine ⟨fun u => (crc.run initial u).toFin, ?_⟩
    intro u v same
    have states : crc.run initial u = crc.run initial v := BitVec.eq_of_toFin_eq same
    intro suffix _
    rw [states]

/-- An always-correct fixed-width checkpoint for at most `B` further octets,
    with the low checksum bit observed at EOF, exists at width `w` exactly
    when `min (B+1) 32 ≤ w`. -/
theorem checkpoint_width (B w : Nat) :
    (∃ encode : List Byte → Fin (2^w), ∀ u v, encode u = encode v →
      crc.Equivalent B (crc.run initial u) (crc.run initial v)) ↔ min (B+1) 32 ≤ w := by
  constructor
  · intro ⟨encode, sound⟩
    exact width_lower B w encode sound
  · intro fits
    have ⟨encode, sound⟩ := width_attained B
    have wider : 2 ^ min (B+1) 32 ≤ 2 ^ w := Nat.pow_le_pow_right (by decide) fits
    refine ⟨fun u => Fin.castLE wider (encode u), ?_⟩
    intro u v same
    have narrow : Fin.castLE wider (encode u) = Fin.castLE wider (encode v) := same
    have values : (Fin.castLE wider (encode u)).val = (Fin.castLE wider (encode v)).val :=
      congrArg (fun x : Fin (2^w) => x.val) narrow
    exact sound u v (Fin.ext values)

end CRCCheckpoint.IEEE

namespace CRCCheckpoint.Widening

/-- In increasing zero-suffix order, the first 32 coordinates form the
    certified independent family. Subsequent coordinates are redundant. -/
def width (B : Nat) := min (B + 1) 32
abbrev Q (B : Nat) := Fin (2 ^ width B)
abbrev Extra (B B' : Nat) := Fin (2 ^ (width B' - width B))

private theorem size_split {B B' : Nat} (h : B ≤ B') :
    2 ^ width B' = 2 ^ width B * 2 ^ (width B' - width B) := by
  rw [← Nat.pow_add]
  have hw : width B ≤ width B' := by unfold width; omega
  congr 1
  omega

def project (B : Nat) {B' : Nat} (_ : B ≤ B') (wide : Q B') : Q B :=
  ⟨wide.val % 2 ^ width B, Nat.mod_lt _ (Nat.two_pow_pos _)⟩

def discarded (B : Nat) {B' : Nat} (h : B ≤ B') (wide : Q B') : Extra B B' :=
  ⟨wide.val / 2 ^ width B, by
    apply (Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _)).mpr
    rw [Nat.mul_comm, ← size_split h]
    exact wide.isLt⟩

def join {B B' : Nat} (h : B ≤ B') (low : Q B) (extra : Extra B B') : Q B' :=
  ⟨low.val + 2 ^ width B * extra.val, by
    rw [size_split h]
    have a := Nat.add_lt_add_right low.isLt (2 ^ width B * extra.val)
    have b := Nat.mul_le_mul_left (2 ^ width B) (Nat.succ_le_of_lt extra.isLt)
    rw [Nat.mul_succ] at b
    omega⟩

theorem project_join {B B' : Nat} (h : B ≤ B') (low : Q B) (extra : Extra B B') :
    project B h (join h low extra) = low :=
  Fin.ext ((Nat.add_mul_mod_self_left ..).trans (Nat.mod_eq_of_lt low.isLt))

theorem discarded_join {B B' : Nat} (h : B ≤ B') (low : Q B) (extra : Extra B B') :
    discarded B h (join h low extra) = extra := by
  apply Fin.ext
  simp [discarded, join, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
    Nat.div_eq_of_lt low.isLt]

theorem join_project {B B' : Nat} (h : B ≤ B') (wide : Q B') :
    join h (project B h wide) (discarded B h wide) = wide :=
  Fin.ext (Nat.mod_add_div ..)

/-- Every fiber, including one specified *before* seeing the history, has
    exactly one lift per extra word. A sound encoder may vary with that fiber. -/
theorem fiber_minimum {B B' w : Nat} (h : B ≤ B') (low : Q B)
    (encode : Q B' → Fin (2^w))
    (decode : Q B → Fin (2^w) → Q B')
    (correct : ∀ wide, project B h wide = low → decode low (encode wide) = wide) :
    width B' - width B ≤ w := by
  let f := fun e : Extra B B' => encode (join h low e)
  have inj : ∀ i j, f i = f j → i = j := by
    intro i j eq
    have same := congrArg (decode low) eq
    change decode low (encode (join h low i)) = decode low (encode (join h low j)) at same
    rw [correct _ (project_join ..), correct _ (project_join ..)] at same
    simpa only [discarded_join] using congrArg (discarded B h) same
  have nd : ((List.finRange (2^(width B' - width B))).map f).Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange _).imp (fun hne eq => hne (inj _ _ eq)))
  have count := nd.length_le_of_subset (l₂ := List.finRange (2^w)) (fun _ _ => List.mem_finRange _)
  simp at count
  exact Nat.le_of_not_gt (fun less => (Nat.not_lt_of_ge count) (Nat.pow_lt_pow_right (by decide) less))

/-- `width B` is the exact fixed checkpoint width for CRC-32: an always-correct
    encoder of `w` bits exists exactly when `width B ≤ w`. -/
theorem width_exact (B w : Nat) :
    (∃ encode : List Byte → Fin (2^w), ∀ u v, encode u = encode v →
      IEEE.crc.Equivalent B (IEEE.crc.run IEEE.initial u) (IEEE.crc.run IEEE.initial v)) ↔
      width B ≤ w :=
  IEEE.checkpoint_width B w

end CRCCheckpoint.Widening
