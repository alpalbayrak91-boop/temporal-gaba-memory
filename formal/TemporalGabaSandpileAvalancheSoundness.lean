/-!
Temporal-GABA-Memory & Multi-Hub Logistics Abelian Sandpile + Dhar Burning + Vendi + 6-Ring Pure-AST Gate
Work Item: IS-AHORTAZ-97DC2B (KONU-4-ONCU-ARGE-VITRIN)
Pure Init (zero external dependencies, 0 sorry, 0 custom axioms, 0 warnings).
-/

namespace TemporalGabaSandpileGate

def topple (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u : Nat) (s : Nat -> Int) : Nat -> Int :=
  fun x =>
    if x = u then s u - (deg u + gamma)
    else s x + adj u x

def laplacianEntry (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u x : Nat) : Int :=
  if x = u then deg u + gamma else -adj u x

theorem abelian_diamond_commutativity
    (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u v : Nat) (huv : u ≠ v) (s : Nat -> Int) (x : Nat) :
    topple adj deg gamma v (topple adj deg gamma u s) x =
    topple adj deg gamma u (topple adj deg gamma v s) x := by
  unfold topple
  by_cases hxu : x = u
  · subst hxu
    have hxv : x ≠ v := huv
    simp [hxv]
    omega
  · by_cases hxv : x = v
    · subst hxv
      simp [hxu]
      omega
    · simp [hxu, hxv]
      omega

theorem topple_preserves_nonneg
    (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u : Nat) (s : Nat -> Int)
    (h_adj : ∀ y, 0 ≤ adj u y)
    (h_nonneg : ∀ y, 0 ≤ s y)
    (h_unstable : deg u + gamma ≤ s u)
    (x : Nat) :
    0 ≤ topple adj deg gamma u s x := by
  unfold topple
  by_cases hxu : x = u
  · subst hxu
    simp
    omega
  · simp [hxu]
    have h1 := h_nonneg x
    have h2 := h_adj x
    omega

theorem topple_equals_laplacian_subtract
    (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u : Nat) (s : Nat -> Int) (x : Nat) :
    topple adj deg gamma u s x = s x - laplacianEntry adj deg gamma u x := by
  unfold topple laplacianEntry
  by_cases hxu : x = u <;> simp [hxu] <;> omega

theorem unstable_preserved_under_other_topple
    (adj : Nat -> Nat -> Int) (deg : Nat -> Int) (gamma : Int)
    (u v : Nat) (huv : u ≠ v) (s : Nat -> Int)
    (h_adj : 0 ≤ adj u v)
    (hv : deg v + gamma ≤ s v) :
    deg v + gamma ≤ topple adj deg gamma u s v := by
  unfold topple
  have hvu : v ≠ u := huv.symm
  simp [hvu]
  omega

theorem topple_mass_balance
    (total_before deg_non_sink sink_deg gamma : Int) :
    total_before - (deg_non_sink + sink_deg + gamma) + deg_non_sink =
    total_before - (sink_deg + gamma) := by
  omega

theorem gaba_bulk_dissipation_strict_drop
    (total_before sink_deg gamma : Int)
    (h_sink : 0 ≤ sink_deg) (h_gamma : 1 ≤ gamma) :
    total_before - (sink_deg + gamma) < total_before := by
  omega

theorem gaba_finite_termination_bound
    (M0 k gamma M_end : Int)
    (h_drop : M_end ≤ M0 - k * gamma)
    (h_nonneg : 0 ≤ M_end) :
    k * gamma ≤ M0 := by
  omega

theorem sink_disconnected_cannot_stabilize
    (M sum_deg n : Int)
    (hn : 1 ≤ n)
    (h_overload : sum_deg ≤ M)
    (h_stable_cap : M ≤ sum_deg - n) :
    False := by
  omega

theorem dhar_max_stable_burns_after_neighbor
    (deg b sv : Int)
    (h_max : sv = deg - 1)
    (h_burned : 1 ≤ b) :
    deg - b ≤ sv := by
  omega

theorem dhar_burning_monotone
    (sv sv' unburned_deg : Int)
    (h_burn : unburned_deg ≤ sv)
    (h_le : sv ≤ sv') :
    unburned_deg ≤ sv' := by
  omega

def wheelTrees : Nat -> Nat
  | 0 => 0
  | 1 => 1
  | 2 => 5
  | k + 3 => 3 * wheelTrees (k + 2) + 2 - wheelTrees (k + 1)

def ladderTrees : Nat -> Nat
  | 0 => 0
  | 1 => 1
  | n + 2 => 4 * ladderTrees (n + 1) - ladderTrees n

theorem oeis_spanning_tree_families_exact :
    wheelTrees 3 = 16 ∧ wheelTrees 4 = 45 ∧ wheelTrees 5 = 121 ∧ wheelTrees 6 = 320 ∧
    ladderTrees 2 = 4 ∧ ladderTrees 3 = 15 ∧ ladderTrees 4 = 56 ∧ ladderTrees 5 = 209 ∧
    4 ^ 2 = 16 ∧ 5 ^ 3 = 125 ∧ 6 ^ 4 = 1296 := by
  decide

theorem vendi_vs2_collapsed_and_orthogonal (k : Nat) (hk : 1 ≤ k) :
    (k * k) / (k * k) = 1 ∧ (k * k) / k = k := by
  have hk0 : k ≠ 0 := by omega
  have hk2 : k * k ≠ 0 := Nat.mul_ne_zero hk0 hk0
  exact ⟨Nat.div_self (Nat.pos_of_ne_zero hk2), Nat.mul_div_right k (Nat.pos_of_ne_zero hk0)⟩

def gateScore (r0 r1 r2 r3 r4 r5 : Int) : Int :=
  if r0 < 0 ∨ r0 > 100 ∨ r1 < 0 ∨ r1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
     r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100 then
    -31000
  else if r0 < 60 ∨ r1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60 then
    -28500
  else
    150 * (r0 + r1 + r2 + r3 + r4 + r5) +
    2 * (r0 * r1 + r1 * r2 + r2 * r3 + r3 * r4 + r4 * r5 + r5 * r0) - 90600

theorem gate_anchors_and_cliff :
    gateScore 59 60 60 60 60 60 = -28500 ∧
    gateScore 60 60 60 60 60 60 = 6600 ∧
    gateScore 60 60 60 60 60 60 - gateScore 59 60 60 60 60 60 = 35100 ∧
    gateScore 100 100 100 100 100 100 = 119400 := by
  decide

theorem gate_out_of_range_reject :
    gateScore (-1) 80 80 80 80 80 = -31000 ∧
    gateScore 101 80 80 80 80 80 = -31000 := by
  decide

theorem gate_cyclic_mixed_hessian
    (r0 r1 r2 r3 r4 r5 : Int)
    (h0 : 60 ≤ r0 ∧ r0 ≤ 99) (h1 : 60 ≤ r1 ∧ r1 ≤ 99)
    (h2 : 60 ≤ r2 ∧ r2 ≤ 100) (h3 : 60 ≤ r3 ∧ r3 ≤ 100)
    (h4 : 60 ≤ r4 ∧ r4 ≤ 100) (h5 : 60 ≤ r5 ∧ r5 ≤ 100) :
    gateScore (r0 + 1) (r1 + 1) r2 r3 r4 r5
    - gateScore (r0 + 1) r1 r2 r3 r4 r5
    - gateScore r0 (r1 + 1) r2 r3 r4 r5
    + gateScore r0 r1 r2 r3 r4 r5 = 2 := by
  unfold gateScore
  have f00 : ¬ (r0 < 0 ∨ r0 > 100 ∨ r1 < 0 ∨ r1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have f10 : ¬ (r0 + 1 < 0 ∨ r0 + 1 > 100 ∨ r1 < 0 ∨ r1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have f01 : ¬ (r0 < 0 ∨ r0 > 100 ∨ r1 + 1 < 0 ∨ r1 + 1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have f11 : ¬ (r0 + 1 < 0 ∨ r0 + 1 > 100 ∨ r1 + 1 < 0 ∨ r1 + 1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have g00 : ¬ (r0 < 60 ∨ r1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  have g10 : ¬ (r0 + 1 < 60 ∨ r1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  have g01 : ¬ (r0 < 60 ∨ r1 + 1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  have g11 : ¬ (r0 + 1 < 60 ∨ r1 + 1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  simp only [f00, f10, f01, f11, g00, g10, g01, g11, ↓reduceIte]
  have hmul : (r0 + 1) * (r1 + 1) = r0 * r1 + r0 + r1 + 1 := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.one_mul, Int.mul_one]
    omega
  have hmul1 : (r0 + 1) * r1 = r0 * r1 + r1 := by
    rw [Int.add_mul, Int.one_mul]
  have hmul2 : r0 * (r1 + 1) = r0 * r1 + r0 := by
    rw [Int.mul_add, Int.mul_one]
  have hmul3 : (r1 + 1) * r2 = r1 * r2 + r2 := by
    rw [Int.add_mul, Int.one_mul]
  have hmul4 : r5 * (r0 + 1) = r5 * r0 + r5 := by
    rw [Int.mul_add, Int.mul_one]
  rw [hmul, hmul1, hmul2, hmul3, hmul4]
  omega

theorem gate_unit_step_strict_monotone
    (r0 r1 r2 r3 r4 r5 : Int)
    (h0 : 60 ≤ r0 ∧ r0 ≤ 99) (h1 : 60 ≤ r1 ∧ r1 ≤ 100)
    (h2 : 60 ≤ r2 ∧ r2 ≤ 100) (h3 : 60 ≤ r3 ∧ r3 ≤ 100)
    (h4 : 60 ≤ r4 ∧ r4 ≤ 100) (h5 : 60 ≤ r5 ∧ r5 ≤ 100) :
    gateScore (r0 + 1) r1 r2 r3 r4 r5 - gateScore r0 r1 r2 r3 r4 r5 ≥ 390 := by
  unfold gateScore
  have f00 : ¬ (r0 < 0 ∨ r0 > 100 ∨ r1 < 0 ∨ r1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have f10 : ¬ (r0 + 1 < 0 ∨ r0 + 1 > 100 ∨ r1 < 0 ∨ r1 > 100 ∨ r2 < 0 ∨ r2 > 100 ∨
                r3 < 0 ∨ r3 > 100 ∨ r4 < 0 ∨ r4 > 100 ∨ r5 < 0 ∨ r5 > 100) := by omega
  have g00 : ¬ (r0 < 60 ∨ r1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  have g10 : ¬ (r0 + 1 < 60 ∨ r1 < 60 ∨ r2 < 60 ∨ r3 < 60 ∨ r4 < 60 ∨ r5 < 60) := by omega
  simp only [f00, f10, g00, g10, ↓reduceIte]
  have hmul1 : (r0 + 1) * r1 = r0 * r1 + r1 := by
    rw [Int.add_mul, Int.one_mul]
  have hmul4 : r5 * (r0 + 1) = r5 * r0 + r5 := by
    rw [Int.mul_add, Int.mul_one]
  rw [hmul1, hmul4]
  omega

#print axioms abelian_diamond_commutativity
#print axioms topple_preserves_nonneg
#print axioms topple_equals_laplacian_subtract
#print axioms gaba_finite_termination_bound
#print axioms dhar_max_stable_burns_after_neighbor
#print axioms oeis_spanning_tree_families_exact
#print axioms vendi_vs2_collapsed_and_orthogonal
#print axioms gate_anchors_and_cliff
#print axioms gate_cyclic_mixed_hessian
#print axioms gate_unit_step_strict_monotone

end TemporalGabaSandpileGate
