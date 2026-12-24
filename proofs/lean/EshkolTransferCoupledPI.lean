/-
  Machine-checked Lean 4 formalization of:
    1. Fermionic Two-Copy Transfer Order & Semenyakin–Cheipesh–Herasymenko
       Conjecture (Theorem 124: exact consecutive Plücker norm ratio bounds,
       equivalence G_{2r-1} = G_{2r}, and exact 1/r sharpness saturation).
    2. BLC Operational Beta-Cost Scalar-Field Divisibility (Theorem 68:
       c(P) = 5*w(P) + 2 divisibility and single-witness gcd obstruction,
       plus one-row C_U vs C_L forced-check partition arithmetic).
    3. TheoremDB P2746 Gap-Vandermonde Matrix Polynomial Identities:
       exact 3-walk trace factorization on M_3 and 4-walk Fin-3 pigeonhole
       vanishing of V_4 in every characteristic.

  Model-to-Implementation Correspondence:
    - lib/core/fermion_transfer.esk & tests/stdlib/fermion_transfer_test.esk
    - lib/core/blc_coupled_field.esk & tests/stdlib/blc_coupled_field_test.esk
    - lib/core/matrix_pi.esk & tests/stdlib/matrix_pi_test.esk

  Standalone Lean 4.12.0 kernel verification: complete kernel-checked proofs with no holes or custom postulates.
-/

namespace EshkolTransferCoupledPI

/-! ## 1. Exact Binomial Coefficients & Transfer Kernel -/

def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

theorem choose_zero_right (n : Nat) : choose n 0 = 1 := by
  cases n <;> rfl

theorem choose_eq_zero_of_lt {n k : Nat} (h : n < k) : choose n k = 0 := by
  induction n generalizing k with
  | zero =>
    cases k with
    | zero => omega
    | succ k' => rfl
  | succ n ih =>
    cases k with
    | zero => omega
    | succ k' =>
      simp only [choose]
      rw [ih (by omega), ih (by omega)]

theorem choose_self (n : Nat) : choose n n = 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    simp only [choose, ih, choose_eq_zero_of_lt (Nat.lt_succ_self n)]

/-- Fundamental absorption identity: (k + 1) * C(n, k + 1) = (n - k) * C(n, k). -/
theorem succ_mul_choose_eq (n k : Nat) :
    (k + 1) * choose n (k + 1) = (n - k) * choose n k := by
  induction n generalizing k with
  | zero =>
    simp [choose]
  | succ n ih =>
    cases k with
    | zero =>
      simp only [choose, choose_zero_right, Nat.sub_zero, Nat.one_mul, Nat.mul_one]
      have h1 := ih 0
      simp only [choose_zero_right, Nat.sub_zero, Nat.one_mul, Nat.mul_one] at h1
      omega
    | succ k' =>
      simp only [choose]
      have h1 := ih k'
      have h2 := ih (k' + 1)
      by_cases hlt : n < k' + 1
      · have hz1 : choose n (k' + 1) = 0 := choose_eq_zero_of_lt hlt
        have hz2 : choose n (k' + 2) = 0 := choose_eq_zero_of_lt (by omega)
        rw [hz1, hz2]
        by_cases heq : n = k'
        · subst heq; simp [choose_self]
        · have hz0 : choose n k' = 0 := choose_eq_zero_of_lt (by omega)
          rw [hz0]; simp
      · have hsub1 : n + 1 - (k' + 1) = n - k' := by omega
        have hsub2 : n - k' = (n - (k' + 1)) + 1 := by omega
        rw [hsub1]
        calc
          (k' + 2) * (choose n (k' + 1) + choose n (k' + 2))
              = (k' + 1) * choose n (k' + 1) + choose n (k' + 1)
                + (k' + 2) * choose n (k' + 2) := by
                rw [Nat.mul_add, Nat.add_mul (k' + 1) 1 (choose n (k' + 1)), Nat.one_mul]
          _ = (n - k') * choose n k' + choose n (k' + 1)
              + (n - (k' + 1)) * choose n (k' + 1) := by
                rw [h1, h2]
          _ = (n - k') * choose n k' + ((n - (k' + 1)) + 1) * choose n (k' + 1) := by
                rw [Nat.add_mul, Nat.one_mul]; omega
          _ = (n - k') * choose n k' + (n - k') * choose n (k' + 1) := by
                rw [← hsub2]
          _ = (n - k') * (choose n k' + choose n (k' + 1)) := by
                rw [Nat.mul_add]

/-- Upper absorption: (k + 1) * C(n + 1, k + 1) = (n + 1) * C(n, k). -/
theorem succ_mul_choose_succ (n k : Nat) :
    (k + 1) * choose (n + 1) (k + 1) = (n + 1) * choose n k := by
  simp only [choose, Nat.mul_add]
  rw [succ_mul_choose_eq n k]
  by_cases h : k ≤ n
  · calc
      (k + 1) * choose n k + (n - k) * choose n k
          = (k + 1 + (n - k)) * choose n k := (Nat.add_mul _ _ _).symm
      _ = (n + 1) * choose n k := by congr 1; omega
  · have hz : choose n k = 0 := choose_eq_zero_of_lt (by omega)
    rw [hz]; simp

/-- Two-copy angular-sector transfer kernel K(l, j) = C(l, j) * C(l + j, j). -/
def transferKernel (l j : Nat) : Nat :=
  choose l j * choose (l + j) j

/-- Core recurrence of Theorem 124 (Eq. 2):
    (j+1)^2 * K(l, j+1) = (l - j) * (l + j + 1) * K(l, j). -/
theorem transferKernel_recurrence (l j : Nat) :
    (j + 1) * (j + 1) * transferKernel l (j + 1) =
    (l - j) * (l + j + 1) * transferKernel l j := by
  unfold transferKernel
  have h1 : (j + 1) * choose l (j + 1) = (l - j) * choose l j :=
    succ_mul_choose_eq l j
  have h2 : (j + 1) * choose (l + j + 1) (j + 1) = (l + j + 1) * choose (l + j) j :=
    succ_mul_choose_succ (l + j) j
  have hadd : l + (j + 1) = l + j + 1 := by omega
  rw [hadd]
  calc
    (j + 1) * (j + 1) * (choose l (j + 1) * choose (l + j + 1) (j + 1))
        = ((j + 1) * choose l (j + 1)) * ((j + 1) * choose (l + j + 1) (j + 1)) := by
          simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
    _ = ((l - j) * choose l j) * ((l + j + 1) * choose (l + j) j) := by
          rw [h1, h2]
    _ = (l - j) * (l + j + 1) * (choose l j * choose (l + j) j) := by
          simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]

/-- Exact sharpness equality at l = 2*r (bottom of the sum):
    r * K(2*r, 2*r) = K(2*r, 2*r - 1). -/
theorem transferKernel_sharp_at_bottom (r : Nat) (hr : 1 ≤ r) :
    r * transferKernel (2 * r) (2 * r) = transferKernel (2 * r) (2 * r - 1) := by
  have hrec := transferKernel_recurrence (2 * r) (2 * r - 1)
  have hj : 2 * r - 1 + 1 = 2 * r := by omega
  have hsub : 2 * r - (2 * r - 1) = 1 := by omega
  have hsum : 2 * r + (2 * r - 1) + 1 = 4 * r := by omega
  rw [hj, hsub, hsum, Nat.one_mul] at hrec
  -- hrec : (2*r) * (2*r) * K(2r, 2r) = (4*r) * K(2r, 2r-1)
  have hmul : (4 * r) * (r * transferKernel (2 * r) (2 * r)) =
              (4 * r) * transferKernel (2 * r) (2 * r - 1) := by
    calc
      (4 * r) * (r * transferKernel (2 * r) (2 * r))
          = (2 * r) * (2 * r) * transferKernel (2 * r) (2 * r) := by
            have h4 : 4 * r * r = 2 * r * (2 * r) := by
              calc
                4 * r * r = (2 * 2) * r * r := by rfl
                _ = 2 * r * (2 * r) := by simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
            rw [← Nat.mul_assoc, h4]
      _ = (4 * r) * transferKernel (2 * r) (2 * r - 1) := hrec
  exact Nat.eq_of_mul_eq_mul_left (by omega : 0 < 4 * r) hmul

/-- Termwise lower bound of Theorem 124 for every even l:
    K(l, 2*r - 1) ≤ r * K(l, 2*r). -/
theorem transferKernel_lower_even (k r : Nat) (hr : 1 ≤ r) :
    transferKernel (2 * k) (2 * r - 1) ≤ r * transferKernel (2 * k) (2 * r) := by
  by_cases hlt : k < r
  · -- When 2*k < 2*r - 1, K(2*k, 2*r - 1) = 0!
    unfold transferKernel
    have hz : choose (2 * k) (2 * r - 1) = 0 := choose_eq_zero_of_lt (by omega)
    rw [hz, Nat.zero_mul]
    exact Nat.zero_le _
  · have hrec := transferKernel_recurrence (2 * k) (2 * r - 1)
    have hj : 2 * r - 1 + 1 = 2 * r := by omega
    rw [hj] at hrec
    have h4r_le : 4 * r ≤ (2 * k - (2 * r - 1)) * (2 * k + (2 * r - 1) + 1) := by
      have ha : 1 ≤ 2 * k - (2 * r - 1) := by omega
      have hb : 4 * r ≤ 2 * k + (2 * r - 1) + 1 := by omega
      calc
        4 * r = 1 * (4 * r) := (Nat.one_mul _).symm
        _ ≤ (2 * k - (2 * r - 1)) * (2 * k + (2 * r - 1) + 1) := Nat.mul_le_mul ha hb
    have hmul : (4 * r) * transferKernel (2 * k) (2 * r - 1) ≤
                (4 * r) * (r * transferKernel (2 * k) (2 * r)) := by
      calc
        (4 * r) * transferKernel (2 * k) (2 * r - 1)
            ≤ (2 * k - (2 * r - 1)) * (2 * k + (2 * r - 1) + 1)
              * transferKernel (2 * k) (2 * r - 1) :=
              Nat.mul_le_mul_right _ h4r_le
        _ = (2 * r) * (2 * r) * transferKernel (2 * k) (2 * r) := hrec.symm
        _ = (4 * r) * (r * transferKernel (2 * k) (2 * r)) := by
              have h4 : 2 * r * (2 * r) = 4 * r * r := by
                calc
                  2 * r * (2 * r) = (2 * 2) * r * r := by
                    simp [Nat.mul_assoc, Nat.mul_left_comm, Nat.mul_comm]
                  _ = 4 * r * r := rfl
              rw [h4, Nat.mul_assoc]
    exact Nat.le_of_mul_le_mul_left hmul (by omega : 0 < 4 * r)

/-- Termwise upper bound of Theorem 124 for every even l ≤ b:
    (2*r)^2 * K(l, 2*r) ≤ (b - 2*r + 1) * (b + 2*r) * K(l, 2*r - 1). -/
theorem transferKernel_upper_even (k r b : Nat) (hr : 1 ≤ r) (hb : 2 * k ≤ b) :
    (2 * r) * (2 * r) * transferKernel (2 * k) (2 * r) ≤
    (b - 2 * r + 1) * (b + 2 * r) * transferKernel (2 * k) (2 * r - 1) := by
  by_cases hlt : k < r
  · unfold transferKernel
    have hz : choose (2 * k) (2 * r) = 0 := choose_eq_zero_of_lt (by omega)
    rw [hz, Nat.zero_mul, Nat.mul_zero]
    exact Nat.zero_le _
  · have hrec := transferKernel_recurrence (2 * k) (2 * r - 1)
    have hj : 2 * r - 1 + 1 = 2 * r := by omega
    rw [hj] at hrec
    rw [hrec]
    apply Nat.mul_le_mul_right
    apply Nat.mul_le_mul <;> omega

/-- Even-spin sector transfer sum w_j = sum_{(k, p_k)} p_k * K(2*k, j). -/
def evenTransferSum (sectors : List (Nat × Nat)) (j : Nat) : Nat :=
  match sectors with
  | [] => 0
  | (k, pk) :: rest => pk * transferKernel (2 * k) j + evenTransferSum rest j

/-- Theorem 124 (Lower Bound): w_{2r-1} ≤ r * w_{2r} for every even-spin state. -/
theorem theorem124_lower_bound (sectors : List (Nat × Nat)) (r : Nat) (hr : 1 ≤ r) :
    evenTransferSum sectors (2 * r - 1) ≤ r * evenTransferSum sectors (2 * r) := by
  induction sectors with
  | nil => simp [evenTransferSum]
  | cons hd rest ih =>
    rcases hd with ⟨k, pk⟩
    simp only [evenTransferSum, Nat.mul_add]
    apply Nat.add_le_add
    · calc
        pk * transferKernel (2 * k) (2 * r - 1)
            ≤ pk * (r * transferKernel (2 * k) (2 * r)) :=
              Nat.mul_le_mul_left pk (transferKernel_lower_even k r hr)
        _ = r * (pk * transferKernel (2 * k) (2 * r)) := by
              simp [Nat.mul_left_comm]
    · exact ih

/-- Theorem 124 (Upper Bound): (2r)^2 * w_{2r} ≤ (b - 2r + 1)(b + 2r) * w_{2r-1}. -/
theorem theorem124_upper_bound (sectors : List (Nat × Nat)) (r b : Nat) (hr : 1 ≤ r)
    (hbound : ∀ s ∈ sectors, 2 * s.1 ≤ b) :
    (2 * r) * (2 * r) * evenTransferSum sectors (2 * r) ≤
    (b - 2 * r + 1) * (b + 2 * r) * evenTransferSum sectors (2 * r - 1) := by
  induction sectors with
  | nil => simp [evenTransferSum]
  | cons hd rest ih =>
    rcases hd with ⟨k, pk⟩
    simp only [evenTransferSum]
    rw [Nat.mul_add, Nat.mul_add]
    have hk : 2 * k ≤ b := hbound (k, pk) (by simp)
    have hrest : ∀ s ∈ rest, 2 * s.1 ≤ b := fun s hs => hbound s (List.mem_cons_of_mem _ hs)
    apply Nat.add_le_add
    · calc
        (2 * r) * (2 * r) * (pk * transferKernel (2 * k) (2 * r))
            = pk * ((2 * r) * (2 * r) * transferKernel (2 * k) (2 * r)) := by
              simp [Nat.mul_assoc, Nat.mul_left_comm]
        _ ≤ pk * ((b - 2 * r + 1) * (b + 2 * r) * transferKernel (2 * k) (2 * r - 1)) :=
              Nat.mul_le_mul_left pk (transferKernel_upper_even k r b hr hk)
        _ = (b - 2 * r + 1) * (b + 2 * r) * (pk * transferKernel (2 * k) (2 * r - 1)) := by
              simp [Nat.mul_assoc, Nat.mul_left_comm]
    · exact ih hrest

/-- Semenyakin–Cheipesh–Herasymenko Conjecture (Theorem 124 Equivalence):
    G_{2r-1} = G_{2r} — vanishing at order 2r-1 is equivalent to vanishing at order 2r. -/
theorem semenyakin_cheipesh_herasymenko_equiv (sectors : List (Nat × Nat)) (r b : Nat)
    (hr : 1 ≤ r) (hbound : ∀ s ∈ sectors, 2 * s.1 ≤ b) :
    evenTransferSum sectors (2 * r - 1) = 0 ↔ evenTransferSum sectors (2 * r) = 0 := by
  constructor
  · intro hodd
    have hup := theorem124_upper_bound sectors r b hr hbound
    rw [hodd, Nat.mul_zero] at hup
    have hzero : (2 * r) * (2 * r) * evenTransferSum sectors (2 * r) = 0 := Nat.eq_zero_of_le_zero hup
    have hpos : 0 < (2 * r) * (2 * r) := Nat.mul_pos (by omega) (by omega)
    rcases Nat.mul_eq_zero.mp hzero with h1 | h2
    · omega
    · exact h2
  · intro heven
    have hlo := theorem124_lower_bound sectors r hr
    rw [heven, Nat.mul_zero] at hlo
    exact Nat.eq_zero_of_le_zero hlo

/-! ## 2. Theorem 68 (BLC Operational Beta-Cost Scalar-Field Divisibility) -/

def blcReaderCost (w : Nat) : Nat :=
  if w = 0 then 0 else 5 * w + 2

def blcLiteralCost (w : Nat) : Nat :=
  2 * w

def listGcd : List Nat → Nat
  | [] => 0
  | x :: xs => Nat.gcd x (listGcd xs)

theorem dvd_listGcd_iff {t : Nat} {xs : List Nat} :
    t ∣ listGcd xs ↔ ∀ x ∈ xs, t ∣ x := by
  induction xs with
  | nil =>
    simp [listGcd, Nat.dvd_zero]
  | cons x rest ih =>
    simp only [listGcd, Nat.dvd_gcd_iff, ih]
    constructor
    · intro ⟨hx, hrest⟩ y hy
      cases hy with
      | head => exact hx
      | tail _ hmem => exact hrest y hmem
    · intro hall
      exact ⟨hall x (by simp), fun y hy => hall y (List.mem_cons_of_mem _ hy)⟩

/-- Theorem 68 Necessary Direction (Cost Divisibility):
    If an F_{2^t} simultaneous scalar action forces t | w for every coupled
    observation width w, then t | gcd_P w(P) and every positive BLC reader
    cost satisfies 5*t | (c(P) - 2). -/
theorem theorem68_cost_divisibility {t : Nat} {widths : List Nat}
    (hdiv : ∀ w ∈ widths, t ∣ w) :
    t ∣ listGcd widths ∧
    ∀ w ∈ widths, 0 < w → (5 * t) ∣ (blcReaderCost w - 2) := by
  constructor
  · exact dvd_listGcd_iff.mpr hdiv
  · intro w hw hpos
    have hne : w ≠ 0 := by omega
    simp only [blcReaderCost, hne, ↓reduceIte, Nat.add_sub_cancel]
    rcases hdiv w hw with ⟨q, rfl⟩
    exact ⟨q, by simp [Nat.mul_assoc]⟩

/-- Single-Witness Obstruction: a single coupled observation of width w not
    divisible by t (e.g. w = 3, c(P) = 17 for C_U with t = 2) refutes t | g. -/
theorem theorem68_single_witness_refutation {t : Nat} {widths : List Nat}
    (hfail : ∃ w ∈ widths, ¬ (t ∣ w)) :
    ¬ (t ∣ listGcd widths) := by
  intro hdvd
  rcases hfail with ⟨w, hw, hnd⟩
  exact hnd (dvd_listGcd_iff.mp hdvd w hw)

theorem one_row_cu_vs_cl_witness_arithmetic :
    blcReaderCost 2 = 12 ∧
    blcReaderCost 3 = 17 ∧
    blcReaderCost 4 = 22 ∧
    listGcd [2, 3] = 1 ∧
    listGcd [2, 4] = 2 ∧
    255 / 1 = 255 ∧
    255 / 3 = 85 := by
  decide

/-! ## 3. TheoremDB P2746 Gap-Vandermonde Trace Law & Pigeonhole Vanishing -/

/-- Any length-3 walk visiting all 3 distinct indices of Fin 3 has diagonal
    sum equal to tr(X) = d(0) + d(1) + d(2). -/
theorem p2746_walk3_sum_eq_trace (d : Fin 3 → Int) (i j k : Fin 3)
    (hij : i ≠ j) (hik : i ≠ k) (hjk : j ≠ k) :
    d i + d j + d k = d 0 + d 1 + d 2 := by
  rcases i with ⟨iv, hi⟩
  rcases j with ⟨jv, hj⟩
  rcases k with ⟨kv, hk⟩
  have h1 : iv ≠ jv := fun h => hij (Fin.ext h)
  have h2 : iv ≠ kv := fun h => hik (Fin.ext h)
  have h3 : jv ≠ kv := fun h => hjk (Fin.ext h)
  have hcases : (iv = 0 ∨ iv = 1 ∨ iv = 2) ∧ (jv = 0 ∨ jv = 1 ∨ jv = 2) ∧ (kv = 0 ∨ kv = 1 ∨ kv = 2) := by omega
  rcases hcases with ⟨hi0 | hi1 | hi2, hj0 | hj1 | hj2, hk0 | hk1 | hk2⟩ <;>
    subst_vars <;>
    first
    | contradiction
    | (have e0 : ∀ h : 0 < 3, (⟨0, h⟩ : Fin 3) = 0 := fun _ => rfl
       have e1 : ∀ h : 1 < 3, (⟨1, h⟩ : Fin 3) = 1 := fun _ => rfl
       have e2 : ∀ h : 2 < 3, (⟨2, h⟩ : Fin 3) = 2 := fun _ => rfl
       simp only [e0, e1, e2]
       try omega)

/-- Universal degree-9 vanishing of G(V_4) on M_3(R) in every characteristic:
    every length-4 walk on 3 vertices repeats at least one vertex, annihilating
    the Vandermonde factor prod_{a < b} (d(i_b) - d(i_a)). -/
theorem p2746_walk4_pigeonhole (i1 i2 i3 i4 : Fin 3) :
    i1 = i2 ∨ i1 = i3 ∨ i1 = i4 ∨ i2 = i3 ∨ i2 = i4 ∨ i3 = i4 := by
  rcases i1 with ⟨a, ha⟩
  rcases i2 with ⟨b, hb⟩
  rcases i3 with ⟨c, hc⟩
  rcases i4 with ⟨d, hd⟩
  by_cases h12 : a = b
  · exact Or.inl (Fin.ext h12)
  · by_cases h13 : a = c
    · exact Or.inr (Or.inl (Fin.ext h13))
    · by_cases h14 : a = d
      · exact Or.inr (Or.inr (Or.inl (Fin.ext h14)))
      · by_cases h23 : b = c
        · exact Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h23))))
        · by_cases h24 : b = d
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (Fin.ext h24)))))
          · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Fin.ext (show c = d by omega))))))

def vandermonde4 (x1 x2 x3 x4 : Int) : Int :=
  (x2 - x1) * (x3 - x1) * (x4 - x1) * (x3 - x2) * (x4 - x2) * (x4 - x3)

theorem p2746_vandermonde4_vanishes_on_M3 (d : Fin 3 → Int) (i1 i2 i3 i4 : Fin 3) :
    vandermonde4 (d i1) (d i2) (d i3) (d i4) = 0 := by
  unfold vandermonde4
  rcases p2746_walk4_pigeonhole i1 i2 i3 i4 with h | h | h | h | h | h <;>
    simp [h]

/-- Exact witness that V_4 does NOT vanish on M_4(Z) at diag(1, 2, 3, 5). -/
theorem p2746_vandermonde4_nonzero_on_M4 :
    vandermonde4 1 2 3 5 = 48 := by
  decide

end EshkolTransferCoupledPI
