import EshkolProbabilitySheafHoare
import EshkolSBLCRelaxation

/-!
# Simpson's universal independent square for finite rational probability spaces

Theorem 4 of *Probability Sheaves and the Giry Monad* (CALCO 2017) specifies
the universal property. Here every map is total and equations between maps
hold pointwise, including on null atoms. `Space` lists every point exactly
once. Its normalized `ExactQ` weights can vanish anywhere on that list.

`finProbPullbacks` instantiates the existing Hoare interface. The proof uses
classical decisions on arbitrary point types. `full_product_disintegration`
relates the strict apex to the rectangular disintegration formula in
`lib/core/grothendieck/probability_sheaves.esk` at #962. This correspondence
is an identity of rational masses for valid input cospans.
-/

namespace EshkolFinProb
open EshkolSBLCRelaxation ExactQ EshkolProbabilitySheafHoare
abbrev Q := ExactQ

/-- Sum over the listed atoms, using the exact rational arithmetic of SBLC. -/
def total (xs : List α) (k : α → Q) : Q :=
  match xs with
  | [] => 0
  | x :: tail => k x + total tail k

private theorem total_zero (xs : List α) : total xs (fun _ => 0) = 0 := by
  induction xs <;> simp_all [total]

private theorem total_add (xs : List α) (f g : α → Q) :
    total xs (fun x => f x + g x) = total xs f + total xs g := by
  induction xs <;> simp_all [total, add_assoc, add_left_comm, add_comm]

private theorem total_scale (xs : List α) (c : Q) (f : α → Q) :
    total xs (fun x => c * f x) = c * total xs f := by
  induction xs <;> simp_all [total, mul_add]

private theorem total_swap (xs : List α) (ys : List β) (f : α → β → Q) :
    total xs (fun x => total ys (f x)) = total ys (fun y => total xs (fun x => f x y)) := by
  induction xs with
  | nil => simp [total, total_zero]
  | cons x xs ih => simp only [total, total_add, ih]

private theorem total_nn (xs : List α) (f : α → Q) (hf : ∀ a, 0 ≤ f a) : 0 ≤ total xs f := by
  induction xs with
  | nil => exact le_refl _
  | cons a xs ih => exact le_trans (hf a) (le_add_nonneg _ ih)

private theorem term_le (xs : List α) (f : α → Q) (hf : ∀ a, 0 ≤ f a)
    {a : α} (ha : a ∈ xs) : f a ≤ total xs f := by
  induction xs with
  | nil => simp at ha
  | cons b xs ih =>
    rcases List.mem_cons.mp ha with h | h
    · subst b; exact le_add_nonneg _ (total_nn xs f hf)
    · exact le_trans (ih h) (by rw [total, add_comm]; exact le_add_nonneg _ (hf b))

private theorem total_delta [DecidableEq α] (xs : List α) (a : α) (q : Q) (nd : xs.Nodup) :
    total xs (fun i => if i = a then q else 0) = if a ∈ xs then q else 0 := by
  induction xs with
  | nil => simp [total]
  | cons b xs ih =>
    obtain ⟨hn, ht⟩ := List.nodup_cons.mp nd
    by_cases h : b = a
    · subst b; simp [total, ih ht, hn]
    · simp [total, ih ht, h, Ne.symm h]

structure Space where
  Point : Type
  atoms : List Point
  nodup : atoms.Nodup
  covers : ∀ a, a ∈ atoms
  mass : Point → Q
  nonneg : ∀ a, 0 ≤ mass a
  normalized : total atoms mass = 1

/-- The test-function presentation of deterministic pushforward. -/
def expect (A : Space) (k : A.Point → Q) := total A.atoms (fun a => A.mass a * k a)

structure Map (A B : Space) where
  run : A.Point → B.Point
  preserve : ∀ k, expect A (fun a => k (run a)) = expect B k

@[ext] theorem Map.ext {f g : Map A B} (h : ∀ x, f.run x = g.run x) : f = g := by
  cases f; cases g; congr; exact funext h

def cat : SmallCat.{1} where
  Obj := Space
  Hom := Map
  id := fun _ => ⟨id, fun _ => rfl⟩
  comp := fun f g => ⟨fun x => f.run (g.run x), fun k => (g.preserve _).trans (f.preserve k)⟩
  id_comp := fun _ => Map.ext fun _ => rfl
  comp_id := fun _ => Map.ext fun _ => rfl
  comp_assoc := fun _ _ _ => Map.ext fun _ => rfl

noncomputable section
open Classical
attribute [local instance] Classical.propDecidable

def gate (p : Prop) (v : Q) : Q := if p then v else 0
private theorem gate_mul (p : Prop) (a b : Q) : a * gate p b = gate p (a*b) := by
  by_cases h : p <;> simp [gate,h]

def law (A : Space) (f : A.Point → β) (b : β) : Q :=
  total A.atoms (fun a => gate (f a = b) (A.mass a))

private theorem atom_sum (A : Space) (a : A.Point) (q : Q) :
    total A.atoms (fun i => gate (i = a) q) = q := by
  simpa [gate, A.covers] using total_delta A.atoms a q A.nodup

private theorem law_id (A : Space) (a : A.Point) : law A id a = A.mass a := by
  unfold law
  apply Eq.trans _ (atom_sum A a (A.mass a))
  apply congrArg (total A.atoms); funext i; by_cases e : i = a <;> simp [gate,e]

private theorem law_eq_expect (A : Space) (f : A.Point → β) (b : β) :
    law A f b = expect A (fun i => gate (f i = b) 1) := by
  simp only [law, expect, gate_mul, mul_one]

theorem map_mass (f : Map A B) (b : B.Point) : law A f.run b = B.mass b := by
  rw [law_eq_expect, f.preserve (fun i => gate (i = b) 1), ← law_id B b]
  exact (law_eq_expect B id b).symm

/-- Integrate by grouping source atoms according to the value of a function. -/
private theorem integrate_law (A B : Space) (f : A.Point → B.Point) (k : B.Point → Q) :
    total B.atoms (fun b => law A f b * k b) = expect A (fun a => k (f a)) := by
  unfold law expect
  have factor (b : B.Point) : (total A.atoms (fun a => gate (f a = b) (A.mass a))) * k b =
      total A.atoms (fun a => k b * gate (f a = b) (A.mass a)) := by rw [mul_comm,total_scale]
  simp only [factor]
  rw [total_swap]
  apply congrArg (total A.atoms); funext a
  apply Eq.trans _ (atom_sum B (f a) (A.mass a * k (f a)))
  apply congrArg (total B.atoms); funext b
  by_cases h : b = f a <;> simp [gate,h,Ne.symm, mul_comm]

def map_of_mass (f : A.Point → B.Point) (h : ∀ b, law A f b = B.mass b) : Map A B :=
  ⟨f, fun k => by rw [← integrate_law A B f k]; simp only [h, expect]⟩

private theorem gate_nn {q : Q} (h : 0 ≤ q) (p : Prop) : 0 ≤ gate p q := by
  by_cases hp : p <;> simp [gate,hp,h,le_refl]

private theorem map_null (f : Map A B) {a : A.Point} (h : B.mass (f.run a) = 0) :
    A.mass a = 0 := by
  have hl := term_le A.atoms (fun x => gate (f.run x = f.run a) (A.mass x))
    (fun x => gate_nn (A.nonneg x) _) (A.covers a)
  change gate _ _ ≤ law A f.run (f.run a) at hl
  rw [map_mass, h] at hl
  exact le_antisymm (by simpa [gate] using hl) (A.nonneg a)

def joint (A : Space) (s : A.Point → β) (t : A.Point → γ) (b : β) (c : γ) : Q :=
  total A.atoms (fun a => gate (s a = b ∧ t a = c) (A.mass a))

private theorem joint_sym (A : Space) (s : A.Point → β) (t : A.Point → γ) (b c) :
    joint A s t b c = joint A t s c b := by simp only [joint, and_comm]

private theorem joint_null (t : Map A C) (s : A.Point → β) (b c) (h : C.mass c = 0) :
    joint A s t.run b c = 0 := by
  unfold joint
  apply Eq.trans _ (total_zero A.atoms)
  apply congrArg (total A.atoms); funext a
  by_cases e : t.run a = c
  · have hz := map_null t (a := a) (e ▸ h)
    simp [gate,hz]
  · simp [gate,e]

private theorem joint_law (A : Space) (s : A.Point → β) (t : A.Point → γ) (b c) :
    joint A s t b c = law A (fun a => (s a,t a)) (b,c) := by
  simp [joint,law,Prod.mk.injEq]

/-- Push a joint table along one coordinate by summing over its fibre. -/
private theorem joint_group (A B : Space) (s : A.Point → B.Point) (t : A.Point → γ)
    (k : B.Point → δ) (e c) :
    total B.atoms (fun b => gate (k b = e) (joint A s t b c)) =
      joint A (fun a => k (s a)) t e c := by
  have distribute (p : Prop) (xs : List A.Point) (w : A.Point → Q) :
      gate p (total xs w) = total xs (fun a => gate p (w a)) := by
    by_cases hp : p <;> simp [gate,hp,total_zero]
  simp only [joint,distribute]
  rw [total_swap]
  apply congrArg (total A.atoms); funext a
  apply Eq.trans _ (atom_sum B (s a) _)
  apply congrArg (total B.atoms); funext b
  by_cases hb : b = s a
  · subst b; by_cases he : k (s a) = e <;> simp [gate,he]
  · simp [gate,hb,Ne.symm hb]

def Indep (s : Map A B) (t : Map A C) (f : Map B Z) (g : Map C Z) : Prop :=
  (∀ a, f.run (s.run a) = g.run (t.run a)) ∧
  ∀ b c, f.run b = g.run c →
    Z.mass (g.run c) * joint A s.run t.run b c = B.mass b * C.mass c

theorem identity_indep (f : Map A B) : Indep f (cat.id A) (cat.id B) f := by
  refine ⟨fun _ => rfl, ?_⟩
  intro b c hc
  change b = f.run c at hc
  subst b
  congr 1
  unfold joint
  apply Eq.trans _ (atom_sum A c (A.mass c))
  apply congrArg (total A.atoms); funext a
  change gate (_ ∧ a = c) _ = _
  by_cases e : a = c <;> simp [gate,e]

theorem symmetric_indep {s : Map A B} {t : Map A C} {f : Map B Z} {g : Map C Z}
    (h : Indep s t f g) : Indep t s g f := by
  refine ⟨fun a => (h.1 a).symm, fun c b e => ?_⟩
  rw [← joint_sym A s.run t.run b c, ← e, h.2 b c e.symm, mul_comm]

private theorem joint_incompat {s : Map A B} {t : Map A C} {f : Map B Z} {g : Map C Z}
    (h : ∀ a, f.run (s.run a) = g.run (t.run a)) {b c} (e : f.run b ≠ g.run c) :
    joint A s.run t.run b c = 0 := by
  unfold joint; apply Eq.trans _ (total_zero A.atoms)
  apply congrArg (total A.atoms); funext a
  have hn : ¬ (s.run a = b ∧ t.run a = c) := by
    intro ⟨hb,hc⟩; exact e (hb ▸ hc ▸ h a)
  simp [gate,hn]

private theorem joint_graph {E : Space} (v : Map C D) (k : C.Point → E.Point) (d e) :
    total C.atoms (fun c => gate (k c = e) (gate (v.run c = d) (C.mass c))) =
      joint C k v.run e d := by
  unfold joint; apply congrArg (total C.atoms); funext c
  by_cases h : k c = e <;> simp [gate,h]

private theorem cancel_mass {r a b : Q} (nn : 0 ≤ r) (hr : r ≠ 0)
    (eq : r*a = r*b) : a = b := by
  have pos : 0 < r := fun hn => hr (le_antisymm hn nn)
  have same : a*r = b*r := by simpa only [mul_comm r] using eq
  apply le_antisymm
  · apply (mul_le_iff_right a b pos).mp; rw [same]; exact le_refl _
  · apply (mul_le_iff_right b a pos).mp; rw [same]; exact le_refl _

/-- Horizontal pasting. Sum the first square along the intermediate fibre,
then cancel its mass. Null intermediate fibres contribute zero on both sides. -/
theorem paste {s : Map A B} {t : Map A C} {u : Map B D} {v : Map C D}
    {k : Map C E} {f : Map D F} {g : Map E F}
    (left : Indep t s v u) (right : Indep k v g f) :
    Indep (cat.comp k t) s g (cat.comp f u) := by
  refine ⟨fun a => (right.1 (t.run a)).trans (congrArg f.run (left.1 a)), ?_⟩
  intro e b he
  let d := u.run b
  change g.run e = f.run d at he
  change F.mass (f.run d) * joint A (fun a => k.run (t.run a)) s.run e b = _
  by_cases hd : D.mass d = 0
  · have hb := map_null u (a := b) hd
    rw [joint_null s _ _ _ hb,hb,mul_zero,mul_zero]
  have cell (c : C.Point) : D.mass d * joint A t.run s.run c b =
      gate (v.run c = d) (B.mass b * C.mass c) := by
    by_cases h : v.run c = d
    · simpa [gate,h,mul_comm] using left.2 c b h
    · rw [joint_incompat left.1 h]; simp [gate,h]
  have step : D.mass d * joint A (fun a => k.run (t.run a)) s.run e b =
      B.mass b * joint C k.run v.run e d := by
    rw [← joint_group A C, ← joint_graph, ← total_scale, ← total_scale]
    apply congrArg (total C.atoms); funext c
    rw [gate_mul,cell,gate_mul,gate_mul]
  have outer := right.2 e d he
  apply cancel_mass (D.nonneg d) hd
  calc
    _ = F.mass (f.run d) * (D.mass d * _) := mul_left_comm _ _ _
    _ = _ := by rw [step, mul_left_comm, outer]; simp only [mul_assoc, mul_left_comm, mul_comm]

/-- Enumerate the full product first, then retain exactly the compatible points. -/
private def grid (xs : List α) (ys : List β) := xs.bind fun x => ys.map (Prod.mk x)

private theorem grid_mem (xs : List α) (ys : List β) (p : α × β) :
    p ∈ grid xs ys ↔ p.1 ∈ xs ∧ p.2 ∈ ys := by
  cases p; simp [grid,List.mem_bind]

private theorem grid_nodup (xs : List α) (ys : List β) (hx : xs.Nodup) (hy : ys.Nodup) :
    (grid xs ys).Nodup := by
  apply List.pairwise_bind.mpr
  constructor
  · intro a _
    exact List.Pairwise.map _ (fun _ _ hn eq => hn (congrArg Prod.snd eq)) hy
  · apply hx.imp
    intro a b h p hp q hq eq
    rcases List.mem_map.mp hp with ⟨_,_,rfl⟩
    rcases List.mem_map.mp hq with ⟨_,_,rfl⟩
    exact h (congrArg Prod.fst eq)

private def keep {α : Type u} (p : α → Prop) (a : α) : Option (Subtype p) :=
  if h : p a then some ⟨a,h⟩ else none

private theorem keep_eq {α : Type u} (p : α → Prop) (a : α) (b : Subtype p) :
    keep p a = some b ↔ a = b.val := by
  by_cases h : p a
  · simp [keep,h,Subtype.ext_iff]
  · simp [keep,h]; intro e; exact h (e ▸ b.property)

private theorem keep_nodup (p : α → Prop) (xs : List α) (h : xs.Nodup) :
    (xs.filterMap (keep p)).Nodup := by
  apply List.Pairwise.filterMap _ _ h
  intro a b hn i hi j hj he
  exact hn (((keep_eq _ _ _).mp hi).trans ((congrArg Subtype.val he).trans ((keep_eq _ _ _).mp hj).symm))

private theorem total_append (xs ys : List α) (k : α → Q) :
    total (xs ++ ys) k = total xs k + total ys k := by
  induction xs <;> simp_all [total,add_assoc]

private theorem total_map (xs : List α) (f : α → β) (k : β → Q) :
    total (xs.map f) k = total xs (fun a => k (f a)) := by
  induction xs <;> simp_all [total]

private theorem total_grid (xs : List α) (ys : List β) (k : α × β → Q) :
    total (grid xs ys) k = total xs (fun a => total ys (fun b => k (a,b))) := by
  induction xs <;> simp_all [grid,List.bind,total,total_append,total_map]

private theorem total_keep (p : α → Prop) (xs : List α) (k : Subtype p → Q) :
    total (xs.filterMap (keep p)) k = total xs (fun a => if h : p a then k ⟨a,h⟩ else 0) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    by_cases h : p a <;> simp [List.filterMap,keep,h,total] at ih ⊢ <;> rw [ih]

def Compatible (f : Map A Z) (g : Map B Z) (p : A.Point × B.Point) :=
  f.run p.1 = g.run p.2

abbrev Pair (f : Map A Z) (g : Map B Z) := Subtype (Compatible f g)

private def pairs (f : Map A Z) (g : Map B Z) :=
  (grid A.atoms B.atoms).filterMap (keep (Compatible f g))

private theorem sum_pairs (f : Map A Z) (g : Map B Z) (k : Pair f g → Q) :
    total (pairs f g) k = total A.atoms (fun a => total B.atoms (fun b =>
      if h : Compatible f g (a,b) then k ⟨(a,b),h⟩ else 0)) := by
  rw [pairs,total_keep,total_grid]

/-- On a compatible pair the mass is p*q/r. The reciprocal is totalized at zero. -/
def pairMass (f : Map A Z) (g : Map B Z) (p : Pair f g) : Q :=
  A.mass p.val.1 * B.mass p.val.2 * inv (Z.mass (f.run p.val.1))

def fullMass (f : Map A Z) (g : Map B Z) (a : A.Point) (b : B.Point) : Q :=
  if h : Compatible f g (a,b) then pairMass f g ⟨(a,b),h⟩ else 0

theorem zero_extension (f : Map A Z) (g : Map B Z) (a b) :
    fullMass f g a b = gate (f.run a = g.run b) ((A.mass a * B.mass b) / Z.mass (f.run a)) := by
  unfold fullMass Compatible gate; split <;> rfl

private theorem inv_nn {q : Q} (hq : 0 ≤ q) : 0 ≤ inv q := by
  by_cases h : q = 0
  · subst q; exact le_refl _
  · have pos : 0 < q := fun hn => h (le_antisymm hn hq)
    apply (mul_le_iff_right 0 _ pos).mp
    rw [zero_mul,mul_comm,mul_inv _ h]
    decide

private theorem full_sym (f : Map A Z) (g : Map B Z) (a b) :
    fullMass f g a b = fullMass g f b a := by
  by_cases e : f.run a = g.run b <;>
    simp [zero_extension,gate,e,Ne.symm, mul_comm]

theorem row_mass (f : Map A Z) (g : Map B Z) (a) :
    total B.atoms (fullMass f g a) = A.mass a := by
  let r := Z.mass (f.run a)
  have eq (b : B.Point) : fullMass f g a b =
      (A.mass a * inv r) * gate (g.run b = f.run a) (B.mass b) := by
    by_cases h : f.run a = g.run b <;>
      simp [fullMass, Compatible, pairMass, gate, h, Ne.symm, Eq.symm, r, mul_assoc, mul_left_comm, mul_comm]
  simp only [funext eq,total_scale]
  change (A.mass a * inv r) * law B g.run (f.run a) = _
  rw [map_mass]
  by_cases h : r = 0
  · rw [map_null f h,zero_mul,zero_mul]
  · exact div_mul_cancel _ r h

theorem col_mass (f : Map A Z) (g : Map B Z) (b) :
    total A.atoms (fun a => fullMass f g a b) = B.mass b := by
  simp only [full_sym f g]; exact row_mass g f b

private theorem pair_norm (f : Map A Z) (g : Map B Z) :
    total (pairs f g) (pairMass f g) = 1 := by
  rw [sum_pairs]
  change total A.atoms (fun a => total B.atoms (fullMass f g a)) = 1
  simp only [row_mass,A.normalized]

def apex (f : Map A Z) (g : Map B Z) : Space where
  Point := Pair f g
  atoms := pairs f g
  nodup := keep_nodup _ _ (grid_nodup _ _ A.nodup B.nodup)
  covers p := List.mem_filterMap.mpr ⟨p.val,(grid_mem _ _ _).mpr ⟨A.covers _,B.covers _⟩,
    (keep_eq _ _ _).mpr rfl⟩
  mass := pairMass f g
  nonneg _ := mul_nonneg (mul_nonneg (A.nonneg _) (B.nonneg _)) (inv_nn (Z.nonneg _))
  normalized := pair_norm f g

private theorem total_scale_right (xs : List α) (k : α → Q) (c : Q) :
    total xs (fun x => k x * c) = total xs k * c := by simp only [mul_comm _ c,total_scale]

/-- Integrals in the strict apex equal integrals on the rectangular table
with incompatible entries extended by zero. This is the full-product convention. -/
theorem integrate_zero_extension (f : Map A Z) (g : Map B Z) (k : A.Point → B.Point → Q) :
    expect (apex f g) (fun p => k p.val.1 p.val.2) =
    total A.atoms (fun a => total B.atoms (fun b => fullMass f g a b * k a b)) := by
  change total (pairs f g) _ = _
  rw [sum_pairs]
  apply congrArg (total A.atoms); funext a
  apply congrArg (total B.atoms); funext b
  by_cases h : Compatible f g (a,b) <;> simp [fullMass,h,apex]

def fstMap (f : Map A Z) (g : Map B Z) : Map (apex f g) A where
  run p := p.val.1
  preserve k := by
    rw [integrate_zero_extension f g (fun a _ => k a)]
    simp only [total_scale_right,row_mass,expect]

def sndMap (f : Map A Z) (g : Map B Z) : Map (apex f g) B where
  run p := p.val.2
  preserve k := by
    rw [integrate_zero_extension f g (fun _ b => k b),total_swap]
    simp only [total_scale_right,col_mass,expect]

def square (f : Map A Z) (g : Map B Z) : SpanData cat f g where
  apex := apex f g
  p1 := fstMap f g
  p2 := sndMap f g
  comm := Map.ext fun p => p.property

theorem joint_coordinates (f : Map A Z) (g : Map B Z) (p : Pair f g) :
    joint (apex f g) (fstMap f g).run (sndMap f g).run p.val.1 p.val.2 = pairMass f g p := by
  apply Eq.trans _ (law_id (apex f g) p)
  unfold joint law
  apply congrArg (total _); funext q
  have eq : ((fstMap f g).run q = p.val.1 ∧ (sndMap f g).run q = p.val.2) ↔ q = p :=
    ⟨fun h => Subtype.ext (Prod.ext h.1 h.2), fun h => h ▸ ⟨rfl,rfl⟩⟩
  simp only [eq,id_eq]

theorem pair_independent (f : Map A Z) (g : Map B Z) :
    Indep (fstMap f g) (sndMap f g) f g := by
  refine ⟨fun p => p.property,fun a b h => ?_⟩
  rw [joint_coordinates f g (⟨(a,b),h⟩ : Pair f g)]
  change Z.mass (g.run b) * ((A.mass a * B.mass b) / Z.mass (f.run a)) = _
  rw [h,mul_comm]
  by_cases hz : Z.mass (g.run b) = 0
  · rw [hz,map_null g hz,mul_zero,mul_zero]
  · exact div_mul_cancel _ _ hz

def pairing {s : Map T A} {t : Map T B} {f : Map A Z} {g : Map B Z}
    (h : ∀ x, f.run (s.run x) = g.run (t.run x)) (x : T.Point) : Pair f g :=
  ⟨(s.run x,t.run x),h x⟩

private theorem law_pairing {s : Map T A} {t : Map T B} {f : Map A Z} {g : Map B Z}
    (h : ∀ x, f.run (s.run x) = g.run (t.run x)) (p : Pair f g) :
    law T (pairing h) p = joint T s.run t.run p.val.1 p.val.2 := by
  unfold law joint
  apply congrArg (total T.atoms); funext x
  have eq : pairing h x = p ↔ s.run x = p.val.1 ∧ t.run x = p.val.2 :=
    ⟨fun e => ⟨congrArg (fun q => q.val.1) e,congrArg (fun q => q.val.2) e⟩,
     fun e => Subtype.ext (Prod.ext e.1 e.2)⟩
  simp only [eq]

def mediator {s : Map T A} {t : Map T B} {f : Map A Z} {g : Map B Z}
    (h : Indep s t f g) : Map T (apex f g) :=
  map_of_mass (pairing h.1) fun p => by
    rw [law_pairing]
    change _ = pairMass f g p
    by_cases hz : Z.mass (g.run p.val.2) = 0
    · rw [joint_null t _ _ _ (map_null g hz)]
      simp [pairMass,map_null g hz]
    · apply cancel_mass (Z.nonneg _) hz
      exact (h.2 _ _ p.property).trans (by
        have eq := (pair_independent f g).2 _ _ p.property
        rw [joint_coordinates f g p] at eq
        exact eq.symm)

theorem universal {f : Map A Z} {g : Map B Z} {s : Map T A} {t : Map T B}
    (h : Indep s t f g) :
    ∃ u : Map T (apex f g), (square f g).Factors s t u ∧
      ∀ v, (square f g).Factors s t v → v = u := by
  refine ⟨mediator h,⟨Map.ext fun _ => rfl,Map.ext fun _ => rfl⟩,fun v hv => ?_⟩
  apply Map.ext; intro x
  exact Subtype.ext (Prod.ext (congrArg (fun k : Map T A => k.run x) hv.1)
    (congrArg (fun k : Map T B => k.run x) hv.2))

def finProbPullbacks : IndepPullbackStruct cat where
  Indep := Indep
  ip1 := identity_indep
  ip2 := symmetric_indep
  ip3 := paste
  pb := square
  pb_indep := pair_independent
  pb_univ := fun _ _ _ _ => universal

/-- Conversely, any strict factorization by a probability morphism enforces
the cell identity on the original cone. -/
theorem indep_of_factor {f : Map A Z} {g : Map B Z} {s : Map T A} {t : Map T B}
    (m : Map T (apex f g)) (h : (square f g).Factors s t m) : Indep s t f g := by
  have ha (x) := congrArg (fun k : Map T A => k.run x) h.1
  have hb (x) := congrArg (fun k : Map T B => k.run x) h.2
  change ∀ x, (m.run x).val.1 = s.run x at ha
  change ∀ x, (m.run x).val.2 = t.run x at hb
  have comm (x) : f.run (s.run x) = g.run (t.run x) := by rw [← ha,← hb]; exact (m.run x).property
  refine ⟨comm, fun a b e => ?_⟩
  let p : Pair f g := ⟨(a,b),e⟩
  have hm : pairing comm = m.run := funext fun x => Subtype.ext (Prod.ext (ha x).symm (hb x).symm)
  have w := law_pairing comm p
  rw [hm,map_mass m] at w
  have eq := (pair_independent f g).2 a b e
  rw [joint_coordinates f g p] at eq
  exact (congrArg (fun q => Z.mass (g.run b)*q) w.symm).trans eq

/-- The pointwise square has precisely the independent cones as its uniquely
factoring probability cones. Factorization itself implies commutativity. -/
theorem indep_iff_unique_factor {f : Map A Z} {g : Map B Z} {s : Map T A} {t : Map T B} :
    Indep s t f g ↔ ∃ u : Map T (apex f g), (square f g).Factors s t u ∧
      ∀ v, (square f g).Factors s t v → v = u :=
  ⟨universal, fun ⟨u,h,_⟩ => indep_of_factor u h⟩

theorem null_fibre_mass (f : Map A Z) (g : Map B Z) (p : Pair f g)
    (h : Z.mass (f.run p.val.1) = 0) : (apex f g).mass p = 0 := by
  change A.mass _ * B.mass _ * inv _ = 0
  rw [map_null f h,zero_mul,zero_mul]

/-- A universal span has exactly one representative for each compatible pair.
There is no positivity condition on the pair. -/
theorem exactly_one_point {f : Map A Z} {g : Map B Z} {P : SpanData cat f g}
    (hp : IsIndependentPullback finProbPullbacks P) (a b) (h : f.run a = g.run b) :
    ∃ x : P.apex.Point, (P.p1.run x = a ∧ P.p2.run x = b) ∧
      ∀ y, P.p1.run y = a → P.p2.run y = b → y = x := by
  obtain ⟨i,_⟩ := pullbacks_unique_up_to_unique_iso hp
    (chosen_isIndependentPullback finProbPullbacks f g)
  let p : Pair f g := ⟨(a,b),h⟩
  refine ⟨i.inv.run p,⟨congrArg (fun k : Map (apex f g) A => k.run p) i.inv_factors.1,
    congrArg (fun k : Map (apex f g) B => k.run p) i.inv_factors.2⟩,?_⟩
  intro y hy hz
  have e : i.hom.run y = p := Subtype.ext (Prod.ext
    ((congrArg (fun k : Map P.apex A => k.run y) i.hom_factors.1).trans hy)
    ((congrArg (fun k : Map P.apex B => k.run y) i.hom_factors.2).trans hz))
  exact (congrArg (fun k : Map P.apex P.apex => k.run y) i.inv_hom).symm.trans (congrArg i.inv.run e)

/-- Integrand used by the rectangular disintegration algorithm, with null
base fibres explicitly assigned the zero conditional kernel. -/
def conditional (f : Map A Z) (a : A.Point) (z : Z.Point) : Q :=
  if Z.mass z = 0 then 0 else gate (f.run a = z) (A.mass a / Z.mass z)

theorem full_product_disintegration (f : Map A Z) (g : Map B Z) (a b) :
    total Z.atoms (fun z => conditional f a z * conditional g b z * Z.mass z) =
      fullMass f g a b := by
  apply Eq.trans _ (atom_sum Z (f.run a) _)
  apply congrArg (total Z.atoms); funext z
  by_cases ez : z = f.run a
  · subst z
    by_cases h0 : Z.mass (f.run a) = 0
    · have zero_div (r : Q) : (0 : Q) / r = 0 := zero_mul _
      simp [conditional,gate,zero_extension,h0,map_null f h0,zero_div]
    · by_cases e : f.run a = g.run b
      · simp only [conditional,if_neg h0,gate,if_pos rfl,if_pos e.symm,zero_extension,if_pos e]
        change (A.mass a * inv _) * (B.mass b * inv _) * _ = _ * inv _
        have move (p q r : Q) : (p * inv r) * (q * inv r) * r = (p*q) * inv r * (r * inv r) := by
          simp only [mul_assoc,mul_left_comm,mul_comm]
        rw [move,mul_inv _ h0,mul_one]
      · simp [conditional,gate,zero_extension,h0,e,Ne.symm e]
  · simp [conditional,gate,ez,Ne.symm ez]

private def indices : (n : Nat) → List (Fin n)
  | 0 => []
  | n+1 => 0 :: (indices n).map Fin.succ

private theorem indices_cover (i : Fin n) : i ∈ indices n := by
  induction n with
  | zero => exact Fin.elim0 i
  | succ n ih => exact Fin.cases (by simp [indices]) (fun k => by simp [indices,ih]) i

private theorem indices_nodup (n : Nat) : (indices n).Nodup := by
  induction n with
  | zero => exact List.Pairwise.nil
  | succ n ih =>
    apply List.nodup_cons.mpr
    exact ⟨by simp [Fin.succ_ne_zero],List.Pairwise.map _ (fun _ _ h e => h (Fin.succ_inj.mp e)) ih⟩

private theorem total_indices (k : Fin n → Q) : total (indices n) k = sum k := by
  induction n with
  | zero => rfl
  | succ n ih => simp [indices,total,sum,total_map,ih]

/-- Use the existing SBLC distribution with its original weights and normalization. -/
def ofDistribution (q : Distribution n) : Space where
  Point := Fin n
  atoms := indices n
  nodup := indices_nodup n
  covers := indices_cover
  mass := q.weight
  nonneg := q.nonneg
  normalized := (total_indices _).trans q.normalized

theorem expect_ofDistribution (q : Distribution n) (k : Fin n → Q) :
    expect (ofDistribution q) k = mean q k := total_indices _

/-! Restrict the existing abstract extension and program-logic laws to FinProb. -/
abbrev extension_transitive := @extEq_trans cat finProbPullbacks
abbrev extension_bind := @extBind_respects_extEq cat finProbPullbacks
abbrev extension_affine := @ext_affine cat finProbPullbacks
abbrev extension_commutative := @ext_commutative cat finProbPullbacks
abbrev extension_left_unit := @ext_left_unit cat
abbrev extension_right_unit := @ext_right_unit cat
abbrev extension_assoc := @ext_assoc cat
abbrev boolean_observations := @theta_eq_iff_extEq cat finProbPullbacks
abbrev weakest_precondition := @wp_respects_extEq cat
abbrev hoare_return := @hoare_HRet cat
abbrev hoare_compose := @hoare_HComp cat
abbrev hoare_function := @hoare_HFunc cat
abbrev hoare_consequence := @hoare_HCons cat
abbrev hoare_constant := @hoare_HConst cat
abbrev hoare_frame := @hoare_HFrame cat
abbrev hoare_frame_strengthened := @hoare_frame_strength cat
abbrev hoare_conditional := @hoare_HCond cat

namespace NullControls

/-- A Dirac law on a whole carrier retains points outside its support. -/
private def dirac (xs : List α) (nd : xs.Nodup) (coverAll : ∀ a, a ∈ xs) (center : α) : Space where
  Point := α
  atoms := xs
  nodup := nd
  covers := coverAll
  mass a := gate (a = center) 1
  nonneg a := gate_nn (by decide : (0 : Q) ≤ 1) (a = center)
  normalized := by simpa [gate,coverAll] using total_delta xs center 1 nd

private theorem dirac_expect (xs : List α) (nd : xs.Nodup) (hc : ∀ a, a ∈ xs)
    (o : α) (k : α → Q) : expect (dirac xs nd hc o) k = k o := by
  apply Eq.trans _ (atom_sum (dirac xs nd hc o) o (k o))
  apply congrArg (total xs); funext a
  by_cases h : a = o <;> simp [dirac,gate,h]

private def observed := dirac [false,true] (by decide) (fun b => by cases b <;> simp) false
private def missing := dirac [()] (by decide) (fun x => by cases x; simp) ()
private def duplicated := dirac [none,some false,some true] (by decide)
  (fun x => by cases x with | none => simp | some b => cases b <;> simp) none

private def includePositive : Map missing observed :=
  ⟨fun _ => false,fun k => by simp only [observed,missing,dirac_expect]⟩

private def collapse : Map duplicated observed :=
  ⟨fun x => Option.isSome x,fun k => by simp only [duplicated,observed,dirac_expect]; rfl⟩

private def sectionAt (tag : Bool) : Map observed duplicated :=
  ⟨fun (b : Bool) => match b with | true => some tag | false => none,
   fun k => by simp only [observed,duplicated,dirac_expect]⟩

private def diagSpan (m : Map T X) : SpanData cat (cat.id X) (cat.id X) :=
  ⟨T,m,m,rfl⟩

private theorem diagonal_indep (m : Map T X) : Indep m m (cat.id X) (cat.id X) := by
  refine ⟨fun _ => rfl,fun b c h => ?_⟩
  change b = c at h
  subst c
  change X.mass b * joint T m.run m.run b b = _
  have eq : joint T m.run m.run b b = law T m.run b := by simp [joint,law]
  rw [eq,map_mass]

theorem missing_null_breaks_existence :
    observed.mass true = 0 ∧
    Indep includePositive includePositive (cat.id observed) (cat.id observed) ∧
    Indep (cat.id observed) (cat.id observed) (cat.id observed) (cat.id observed) ∧
    ¬ ∃ u, (diagSpan includePositive).Factors (cat.id observed) (cat.id observed) u := by
  refine ⟨by simp [observed,dirac,gate],diagonal_indep _,diagonal_indep _,?_⟩
  rintro ⟨u,h,_⟩
  have bad : false = true := congrArg (fun k : Map observed observed => k.run true) h
  contradiction

theorem duplicate_null_breaks_uniqueness :
    duplicated.mass (some false) = 0 ∧ duplicated.mass (some true) = 0 ∧
    Indep collapse collapse (cat.id observed) (cat.id observed) ∧
    ∃ u v, (diagSpan collapse).Factors (cat.id observed) (cat.id observed) u ∧
      (diagSpan collapse).Factors (cat.id observed) (cat.id observed) v ∧ u ≠ v := by
  have factors (tag : Bool) : (diagSpan collapse).Factors (cat.id observed)
      (cat.id observed) (sectionAt tag) := by
    have h : cat.comp collapse (sectionAt tag) = cat.id observed :=
      Map.ext fun x => by cases x <;> rfl
    exact ⟨h,h⟩
  refine ⟨by simp [duplicated,dirac,gate],by simp [duplicated,dirac,gate],diagonal_indep _,
    sectionAt false,sectionAt true,factors _,factors _,?_⟩
  intro h
  have bad : some false = some true := congrArg (fun k : Map observed duplicated => k.run true) h
  contradiction

end NullControls
end
end EshkolFinProb

#print axioms EshkolFinProb.finProbPullbacks
#print axioms EshkolFinProb.paste
#print axioms EshkolFinProb.indep_iff_unique_factor
#print axioms EshkolFinProb.exactly_one_point
#print axioms EshkolFinProb.full_product_disintegration
#print axioms EshkolFinProb.NullControls.missing_null_breaks_existence
#print axioms EshkolFinProb.NullControls.duplicate_null_breaks_uniqueness
#print axioms EshkolFinProb.extension_commutative
#print axioms EshkolFinProb.hoare_frame
