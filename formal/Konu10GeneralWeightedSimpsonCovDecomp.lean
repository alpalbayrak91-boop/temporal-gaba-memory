/-!
KONU-10-DISIPLINLERARASI-BILIM — Pure Init Lean 4.36.0 Formalization (FLEX-202611290313-6B7290)
Universal Weighted Law of Total Covariance (Cov_total = Cov_between + Cov_within),
Law of Total Variance, OLS Slope Convex Combination, and Exact Necessary & Sufficient
Simpson Sign-Reversal Theorems for Arbitrary Finite Weighted Partitions (arbitrary K groups,
arbitrary group sizes n_k, arbitrary non-zero rational weights w_i).

Zero external imports, zero sorry, zero custom axioms, zero decide.

Scope (what this file proves vs. does not prove):
- PROVES: Universal exact-rational (Rat) algebraic identities for arbitrary finite
  partitions G : List (List WeightedObs) with non-zero group and total weights: Weighted Law
  of Total Covariance, Law of Total Variance, OLS slope convex decomposition, bidirectional
  (negative-pooled and positive-pooled) necessary & sufficient Simpson sign-reversal conditions
  and between-share bounds (>= 1, > 1), and stratum-centering deconfounding soundness
  (covBetween (centerPart G) = 0, covTotal (centerPart G) = covWithin G, Simpson impossibility),
  plus two concrete rational witnesses.
- DOES NOT PROVE: IEEE-754 floating-point rounding bounds, infinite/continuous measure
  spaces, or causal identification outside finite weighted stratification.
-/

namespace Konu10GeneralWeightedSimpson

/-- A weighted bivariate observation (w, x, y) over exact rationals. -/
structure WeightedObs where
  w : Rat
  x : Rat
  y : Rat
  deriving DecidableEq, Repr

/-- Total weight of a group. -/
def grpW : List WeightedObs → Rat
  | [] => 0
  | o :: rest => o.w + grpW rest

/-- Weighted sum of x in a group. -/
def grpX : List WeightedObs → Rat
  | [] => 0
  | o :: rest => o.w * o.x + grpX rest

/-- Weighted sum of y in a group. -/
def grpY : List WeightedObs → Rat
  | [] => 0
  | o :: rest => o.w * o.y + grpY rest

/-- Weighted sum of x * y in a group. -/
def grpXY : List WeightedObs → Rat
  | [] => 0
  | o :: rest => o.w * o.x * o.y + grpXY rest

/-- Centered weighted cross-product sum of a group around arbitrary reference (mx, my). -/
def grpCenteredSXY (mx my : Rat) : List WeightedObs → Rat
  | [] => 0
  | o :: rest => o.w * (o.x - mx) * (o.y - my) + grpCenteredSXY mx my rest

/-- Within-group centered weighted cross-product sum around the group's own weighted mean. -/
def grpWithinSXY (g : List WeightedObs) : Rat :=
  grpCenteredSXY (grpX g / grpW g) (grpY g / grpW g) g

/-- Partition-level total weight. -/
def partW : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpW g + partW gs

/-- Partition-level weighted sum of x. -/
def partX : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpX g + partX gs

/-- Partition-level weighted sum of y. -/
def partY : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpY g + partY gs

/-- Partition-level weighted sum of x * y. -/
def partXY : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpXY g + partXY gs

/-- Sum of group-mean cross-products ∑_g (X_g * Y_g) / W_g. -/
def partBetweenCross : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => (grpX g * grpY g) / grpW g + partBetweenCross gs

/-- Total centered SXY around arbitrary (mx, my). -/
def partSXYTotalAt (mx my : Rat) : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpCenteredSXY mx my g + partSXYTotalAt mx my gs

/-- Between-group centered SXY around arbitrary (mx, my). -/
def partSXYBetweenAt (mx my : Rat) : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs =>
      grpW g * (grpX g / grpW g - mx) * (grpY g / grpW g - my) + partSXYBetweenAt mx my gs

/-- Total centered weighted cross-product sum SXY_total(G). -/
def sxyTotal (G : List (List WeightedObs)) : Rat :=
  partSXYTotalAt (partX G / partW G) (partY G / partW G) G

/-- Between-group centered weighted cross-product sum SXY_between(G). -/
def sxyBetween (G : List (List WeightedObs)) : Rat :=
  partSXYBetweenAt (partX G / partW G) (partY G / partW G) G

/-- Within-group centered weighted cross-product sum SXY_within(G). -/
def sxyWithin : List (List WeightedObs) → Rat
  | [] => 0
  | g :: gs => grpWithinSXY g + sxyWithin gs

/-- Weighted total, between, and within covariances. -/
def covTotal (G : List (List WeightedObs)) : Rat := sxyTotal G / partW G
def covBetween (G : List (List WeightedObs)) : Rat := sxyBetween G / partW G
def covWithin (G : List (List WeightedObs)) : Rat := sxyWithin G / partW G

/-- Diagonal map (w, x, y) ↦ (w, x, x) to obtain variance as Cov(X, X). -/
def diagObs (o : WeightedObs) : WeightedObs := ⟨o.w, o.x, o.x⟩
def diagPart (G : List (List WeightedObs)) : List (List WeightedObs) :=
  G.map (List.map diagObs)

def varTotal (G : List (List WeightedObs)) : Rat := covTotal (diagPart G)
def varBetween (G : List (List WeightedObs)) : Rat := covBetween (diagPart G)
def varWithin (G : List (List WeightedObs)) : Rat := covWithin (diagPart G)

/-! ### Core Exact Rational Helper Lemmas -/

private theorem rat_mul_div_cancel (a b : Rat) (hb : b ≠ 0) : b * (a / b) = a := by
  rw [Rat.div_def, ← Rat.mul_assoc, Rat.mul_comm b a, Rat.mul_assoc, Rat.mul_inv_cancel b hb, Rat.mul_one]

private theorem rat_div_mul_div_mul (a b c : Rat) (hc : c ≠ 0) :
    (a / c) * (b / c) * c = (a * b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def]
  have h1 : a * c⁻¹ * (b * c⁻¹) * c = a * b * c⁻¹ * (c⁻¹ * c) := by grind
  rw [h1, Rat.inv_mul_cancel c hc, Rat.mul_one]

private theorem rat_mul_div_assoc (a b c : Rat) : a * (b / c) = (a * b) / c := by
  rw [Rat.div_def, Rat.div_def, Rat.mul_assoc]

private theorem rat_div_mul_assoc (a b c : Rat) : (a / c) * b = (a * b) / c := by
  rw [Rat.div_def, Rat.div_def]
  grind

private theorem rat_add_div (a b c : Rat) : (a + b) / c = a / c + b / c := by
  rw [Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]

private theorem rat_inv_neg (b : Rat) (hb : b < 0) : b⁻¹ < 0 := by
  have hpos : 0 < -b := by grind
  have hinv : 0 < (-b)⁻¹ := Rat.inv_pos.mpr hpos
  have h1 : b * b⁻¹ = 1 := Rat.mul_inv_cancel b (by grind)
  have h2 : (-b) * (-b)⁻¹ = 1 := Rat.mul_inv_cancel (-b) (by grind)
  have hsum : (-b) * (b⁻¹ + (-b)⁻¹) = 0 := by grind
  have hzero : (-b)⁻¹ * ((-b) * (b⁻¹ + (-b)⁻¹)) = 0 := by rw [hsum, Rat.mul_zero]
  rw [← Rat.mul_assoc, Rat.inv_mul_cancel (-b) (by grind), Rat.one_mul] at hzero
  grind

private theorem rat_neg_div_neg_ge_one (a b : Rat) (hb : b < 0) (hab : a ≤ b) : 1 ≤ a / b := by
  have hbne : b ≠ 0 := by grind
  have hinv_neg : b⁻¹ < 0 := rat_inv_neg b hb
  have hsub : 0 ≤ b - a := by grind
  have h1 : 0 ≤ (b - a) * (-b⁻¹) := Rat.mul_nonneg hsub (by grind)
  have h2 : b * b⁻¹ - a * b⁻¹ ≤ 0 := by grind
  rw [Rat.mul_inv_cancel b hbne] at h2
  rw [Rat.div_def]
  grind

private theorem rat_neg_div_neg_gt_one (a b : Rat) (hb : b < 0) (hab : a < b) : 1 < a / b := by
  have hbne : b ≠ 0 := by grind
  have hinv_neg : b⁻¹ < 0 := rat_inv_neg b hb
  have hsub : 0 < b - a := by grind
  have h1 : 0 < (b - a) * (-b⁻¹) := Rat.mul_pos hsub (by grind)
  have h2 : b * b⁻¹ - a * b⁻¹ < 0 := by grind
  rw [Rat.mul_inv_cancel b hbne] at h2
  rw [Rat.div_def]
  grind

/-! ### Theorem 1–4: Universal Weighted Law of Total Covariance -/

/-- Bilinear expansion of centered cross-products for an arbitrary group. -/
theorem grpCenteredSXY_expand (mx my : Rat) (g : List WeightedObs) :
    grpCenteredSXY mx my g = grpXY g - my * grpX g - mx * grpY g + mx * my * grpW g := by
  induction g with
  | nil => simp [grpCenteredSXY, grpXY, grpX, grpY, grpW]; grind
  | cons o rest ih =>
      simp [grpCenteredSXY, grpXY, grpX, grpY, grpW, ih]
      grind

/-- Theorem 1: Exact within-group centering identity for any group with W(g) ≠ 0. -/
theorem group_centered_sxy_eq (g : List WeightedObs) (hw : grpW g ≠ 0) :
    grpWithinSXY g = grpXY g - (grpX g * grpY g) / grpW g := by
  unfold grpWithinSXY
  rw [grpCenteredSXY_expand]
  have h1 : (grpY g / grpW g) * grpX g = (grpX g * grpY g) / grpW g := by
    rw [rat_div_mul_assoc, Rat.mul_comm (grpY g) (grpX g)]
  have h2 : (grpX g / grpW g) * grpY g = (grpX g * grpY g) / grpW g := by
    rw [rat_div_mul_assoc]
  have h3 : (grpX g / grpW g) * (grpY g / grpW g) * grpW g = (grpX g * grpY g) / grpW g :=
    rat_div_mul_div_mul (grpX g) (grpY g) (grpW g) hw
  rw [h1, h2, h3]
  grind

/-- Partition-level bilinear expansion of total centered SXY. -/
theorem partSXYTotalAt_expand (mx my : Rat) (G : List (List WeightedObs)) :
    partSXYTotalAt mx my G = partXY G - my * partX G - mx * partY G + mx * my * partW G := by
  induction G with
  | nil => simp [partSXYTotalAt, partXY, partX, partY, partW]; grind
  | cons g gs ih =>
      simp [partSXYTotalAt, partXY, partX, partY, partW, grpCenteredSXY_expand, ih]
      grind

/-- Theorem 2: Exact total centered SXY identity for any partition with W_tot(G) ≠ 0. -/
theorem total_centered_sxy_eq (G : List (List WeightedObs)) (hW : partW G ≠ 0) :
    sxyTotal G = partXY G - (partX G * partY G) / partW G := by
  unfold sxyTotal
  rw [partSXYTotalAt_expand]
  have h1 : (partY G / partW G) * partX G = (partX G * partY G) / partW G := by
    rw [rat_div_mul_assoc, Rat.mul_comm (partY G) (partX G)]
  have h2 : (partX G / partW G) * partY G = (partX G * partY G) / partW G := by
    rw [rat_div_mul_assoc]
  have h3 : (partX G / partW G) * (partY G / partW G) * partW G = (partX G * partY G) / partW G :=
    rat_div_mul_div_mul (partX G) (partY G) (partW G) hW
  rw [h1, h2, h3]
  grind

/-- Partition-level expansion of between-group centered SXY. -/
theorem partSXYBetweenAt_expand (mx my : Rat) (G : List (List WeightedObs))
    (hG : ∀ g ∈ G, grpW g ≠ 0) :
    partSXYBetweenAt mx my G =
      partBetweenCross G - my * partX G - mx * partY G + mx * my * partW G := by
  induction G with
  | nil => simp [partSXYBetweenAt, partBetweenCross, partX, partY, partW]; grind
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      simp only [partSXYBetweenAt, partBetweenCross, partX, partY, partW, ih hgs]
      have hterm : grpW g * (grpX g / grpW g - mx) * (grpY g / grpW g - my) =
          (grpX g * grpY g) / grpW g - my * grpX g - mx * grpY g + mx * my * grpW g := by
        have ha : grpW g * (grpX g / grpW g) = grpX g := rat_mul_div_cancel (grpX g) (grpW g) hgw
        have hb : grpW g * (grpY g / grpW g) = grpY g := rat_mul_div_cancel (grpY g) (grpW g) hgw
        have hc : grpW g * (grpX g / grpW g) * (grpY g / grpW g) = (grpX g * grpY g) / grpW g := by
          rw [ha, rat_mul_div_assoc]
        have hd : grpW g * (grpX g / grpW g) * my = my * grpX g := by rw [ha]; grind
        have he : grpW g * mx * (grpY g / grpW g) = mx * grpY g := by
          calc grpW g * mx * (grpY g / grpW g)
              = mx * (grpW g * (grpY g / grpW g)) := by grind
            _ = mx * grpY g := by rw [hb]
        calc grpW g * (grpX g / grpW g - mx) * (grpY g / grpW g - my)
            = grpW g * (grpX g / grpW g) * (grpY g / grpW g)
              - grpW g * (grpX g / grpW g) * my
              - grpW g * mx * (grpY g / grpW g)
              + mx * my * grpW g := by grind
          _ = (grpX g * grpY g) / grpW g - my * grpX g - mx * grpY g + mx * my * grpW g := by
              rw [hc, hd, he]
      rw [hterm]
      grind

/-- Theorem 3: Exact between-group centered SXY identity. -/
theorem between_centered_sxy_eq (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyBetween G = partBetweenCross G - (partX G * partY G) / partW G := by
  unfold sxyBetween
  rw [partSXYBetweenAt_expand _ _ G hG]
  have h1 : (partY G / partW G) * partX G = (partX G * partY G) / partW G := by
    rw [rat_div_mul_assoc, Rat.mul_comm (partY G) (partX G)]
  have h2 : (partX G / partW G) * partY G = (partX G * partY G) / partW G := by
    rw [rat_div_mul_assoc]
  have h3 : (partX G / partW G) * (partY G / partW G) * partW G = (partX G * partY G) / partW G :=
    rat_div_mul_div_mul (partX G) (partY G) (partW G) hW
  rw [h1, h2, h3]
  grind

/-- Exact within-group SXY sum identity across all groups. -/
theorem within_centered_sxy_eq (G : List (List WeightedObs))
    (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyWithin G = partXY G - partBetweenCross G := by
  induction G with
  | nil => simp [sxyWithin, partXY, partBetweenCross]; grind
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      simp only [sxyWithin, partXY, partBetweenCross, group_centered_sxy_eq g hgw, ih hgs]
      grind

/-- Theorem 4a: Universal weighted SXY decomposition for arbitrary K groups and arbitrary sizes. -/
theorem sxy_total_eq_between_plus_within (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyTotal G = sxyBetween G + sxyWithin G := by
  rw [total_centered_sxy_eq G hW, between_centered_sxy_eq G hW hG, within_centered_sxy_eq G hG]
  grind

/-- Theorem 4b: Universal Weighted Law of Total Covariance: Cov_total = Cov_between + Cov_within. -/
theorem cov_total_eq_between_plus_within (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    covTotal G = covBetween G + covWithin G := by
  unfold covTotal covBetween covWithin
  rw [sxy_total_eq_between_plus_within G hW hG, rat_add_div]

/-! ### Theorem 5: Universal Weighted Law of Total Variance -/

private theorem grpW_map_diag (g : List WeightedObs) : grpW (g.map diagObs) = grpW g := by
  induction g with
  | nil => rfl
  | cons o rest ih => simp [grpW, diagObs, ih]

private theorem partW_diag (G : List (List WeightedObs)) : partW (diagPart G) = partW G := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      unfold diagPart at ih ⊢
      simp only [List.map, partW, grpW_map_diag, ih]

/-- Theorem 5: Universal Weighted Law of Total Variance: Var_total = Var_between + Var_within. -/
theorem var_total_eq_between_plus_within (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    varTotal G = varBetween G + varWithin G := by
  unfold varTotal varBetween varWithin
  apply cov_total_eq_between_plus_within
  · rw [partW_diag]; exact hW
  · intro g' hg'
    simp only [diagPart, List.mem_map] at hg'
    rcases hg' with ⟨g, hg, rfl⟩
    rw [grpW_map_diag]
    exact hG g hg

/-! ### Theorems 6–10: Exact Simpson Sign-Reversal & OLS Slope Convexity -/

/-- Theorem 6: Necessary & sufficient algebraic condition for Simpson sign-reversal
    (pooled covariance strictly negative while within-group covariance is non-negative). -/
theorem simpson_sign_reversal_iff (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    covTotal G < 0 ↔ covBetween G < -covWithin G := by
  rw [cov_total_eq_between_plus_within G hW hG]
  grind

/-- Theorem 7: Under non-negative within-group covariance, negative pooled covariance
    strictly forces negative between-group covariance of magnitude at least |Cov_total|. -/
theorem simpson_necessary_negative_between (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_nonneg : 0 ≤ covWithin G) (htot_neg : covTotal G < 0) :
    covBetween G < 0 ∧ covBetween G ≤ covTotal G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  grind

/-- Theorem 8a: Simpson between-share bound (>= 1, i.e., >= 100%) whenever Cov_within >= 0 and Cov_total < 0. -/
theorem simpson_between_share_ge_one (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_nonneg : 0 ≤ covWithin G) (htot_neg : covTotal G < 0) :
    1 ≤ covBetween G / covTotal G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  exact rat_neg_div_neg_ge_one (covBetween G) (covTotal G) htot_neg (by grind)

/-- Theorem 8b: Strict Simpson between-share bound (> 1, i.e., > 100%) whenever Cov_within > 0 and Cov_total < 0.
    Formally explains empirical between-shares > 100% (e.g., 102.64% in 5-kingdom UniProt proteomes). -/
theorem simpson_between_share_gt_one (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_pos : 0 < covWithin G) (htot_neg : covTotal G < 0) :
    1 < covBetween G / covTotal G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  exact rat_neg_div_neg_gt_one (covBetween G) (covTotal G) htot_neg (by grind)

/-- Theorem 9: Exact OLS slope convex combination identity:
    b_total = (Var_between / Var_total) * b_between + (Var_within / Var_total) * b_within. -/
theorem ols_slope_convex_decomposition (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hvb : varBetween G ≠ 0) (hvw : varWithin G ≠ 0) (hvt : varTotal G ≠ 0) :
    covTotal G / varTotal G =
      (varBetween G / varTotal G) * (covBetween G / varBetween G) +
      (varWithin G / varTotal G) * (covWithin G / varWithin G) ∧
    varBetween G / varTotal G + varWithin G / varTotal G = 1 := by
  have hcov := cov_total_eq_between_plus_within G hW hG
  have hvar := var_total_eq_between_plus_within G hW hG
  constructor
  · have h1 : (varBetween G / varTotal G) * (covBetween G / varBetween G) = covBetween G / varTotal G := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      have ha : varBetween G * (varTotal G)⁻¹ * (covBetween G * (varBetween G)⁻¹) =
          covBetween G * (varTotal G)⁻¹ * (varBetween G * (varBetween G)⁻¹) := by grind
      rw [ha, Rat.mul_inv_cancel (varBetween G) hvb, Rat.mul_one]
    have h2 : (varWithin G / varTotal G) * (covWithin G / varWithin G) = covWithin G / varTotal G := by
      rw [Rat.div_def, Rat.div_def, Rat.div_def]
      have ha : varWithin G * (varTotal G)⁻¹ * (covWithin G * (varWithin G)⁻¹) =
          covWithin G * (varTotal G)⁻¹ * (varWithin G * (varWithin G)⁻¹) := by grind
      rw [ha, Rat.mul_inv_cancel (varWithin G) hvw, Rat.mul_one]
    rw [h1, h2, ← rat_add_div, ← hcov]
  · rw [← rat_add_div, ← hvar, Rat.div_def, Rat.mul_inv_cancel (varTotal G) hvt]

/-- Theorem 10: Exact necessary & sufficient condition for OLS slope sign reversal
    when Var_total > 0, Var_between > 0, Var_within > 0. -/
theorem simpson_slope_reversal_iff (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hvb : 0 < varBetween G) (hvw : 0 < varWithin G) :
    covTotal G / varTotal G < 0 ↔
      varBetween G * (covBetween G / varBetween G) < -(varWithin G * (covWithin G / varWithin G)) := by
  have hvar := var_total_eq_between_plus_within G hW hG
  have hvt_pos : 0 < varTotal G := by grind
  have hvb_ne : varBetween G ≠ 0 := by grind
  have hvw_ne : varWithin G ≠ 0 := by grind
  have h1 : varBetween G * (covBetween G / varBetween G) = covBetween G :=
    rat_mul_div_cancel (covBetween G) (varBetween G) hvb_ne
  have h2 : varWithin G * (covWithin G / varWithin G) = covWithin G :=
    rat_mul_div_cancel (covWithin G) (varWithin G) hvw_ne
  rw [h1, h2, ← simpson_sign_reversal_iff G hW hG]
  have hinv_pos : 0 < (varTotal G)⁻¹ := Rat.inv_pos.mpr hvt_pos
  constructor
  · intro hlt
    rw [Rat.div_def] at hlt
    match Decidable.em (covTotal G < 0) with
    | Or.inl h => exact h
    | Or.inr h =>
        have hnn : 0 ≤ covTotal G := by grind
        have : 0 ≤ covTotal G * (varTotal G)⁻¹ := Rat.mul_nonneg hnn (by grind)
        grind
  · intro hlt
    rw [Rat.div_def]
    have hpos : 0 < (-covTotal G) * (varTotal G)⁻¹ := Rat.mul_pos (by grind) hinv_pos
    grind

/-! ### Theorems 11–12: Concrete Unequal-Size, Non-Uniform-Weight Witnesses -/

/-- 3-group unequal-size (3, 2, 4) Matlach-style (w = 1/x) weighted Simpson witness. -/
def matlachWeighted3Group : List (List WeightedObs) :=
  [ [⟨1, 1, 20⟩, ⟨1 / 2, 2, 22⟩, ⟨1 / 3, 3, 25⟩],
    [⟨1 / 4, 4, 10⟩, ⟨1 / 6, 6, 12⟩],
    [⟨1 / 8, 8, 4⟩, ⟨1 / 10, 10, 5⟩, ⟨1 / 12, 12, 6⟩, ⟨1 / 15, 15, 7⟩] ]

private def mg1 : List WeightedObs := [⟨1, 1, 20⟩, ⟨1 / 2, 2, 22⟩, ⟨1 / 3, 3, 25⟩]
private def mg2 : List WeightedObs := [⟨1 / 4, 4, 10⟩, ⟨1 / 6, 6, 12⟩]
private def mg3 : List WeightedObs := [⟨1 / 8, 8, 4⟩, ⟨1 / 10, 10, 5⟩, ⟨1 / 12, 12, 6⟩, ⟨1 / 15, 15, 7⟩]

/-- Theorem 11: Every single group in matlachWeighted3Group has strictly positive within-SXY,
    yet pooled SXY is strictly negative (-1611/35) and between-share = 173552/159489 > 1. -/
theorem matlach_weighted_3group_simpson_witness :
    (∀ g ∈ matlachWeighted3Group, grpWithinSXY g > 0) ∧
    sxyWithin matlachWeighted3Group = 2009 / 495 ∧
    sxyBetween matlachWeighted3Group = -173552 / 3465 ∧
    sxyTotal matlachWeighted3Group = -1611 / 35 ∧
    covBetween matlachWeighted3Group / covTotal matlachWeighted3Group = 173552 / 159489 ∧
    1 < covBetween matlachWeighted3Group / covTotal matlachWeighted3Group := by
  have hM : matlachWeighted3Group = [mg1, mg2, mg3] := rfl
  have hw1 : grpW mg1 = 11 / 6 := by simp [mg1, grpW]; grind
  have hw2 : grpW mg2 = 5 / 12 := by simp [mg2, grpW]; grind
  have hw3 : grpW mg3 = 3 / 8 := by simp [mg3, grpW]; grind
  have hx1 : grpX mg1 = 3 := by simp [mg1, grpX]; grind
  have hx2 : grpX mg2 = 2 := by simp [mg2, grpX]; grind
  have hx3 : grpX mg3 = 4 := by simp [mg3, grpX]; grind
  have hy1 : grpY mg1 = 118 / 3 := by simp [mg1, grpY]; grind
  have hy2 : grpY mg2 = 9 / 2 := by simp [mg2, grpY]; grind
  have hy3 : grpY mg3 = 59 / 30 := by simp [mg3, grpY]; grind
  have hxy1 : grpXY mg1 = 67 := by simp [mg1, grpXY]; grind
  have hxy2 : grpXY mg2 = 22 := by simp [mg2, grpXY]; grind
  have hxy3 : grpXY mg3 = 22 := by simp [mg3, grpXY]; grind
  have hg1 : grpWithinSXY mg1 = 29 / 11 := by
    rw [group_centered_sxy_eq mg1 (by grind), hxy1, hx1, hy1, hw1]; grind
  have hg2 : grpWithinSXY mg2 = 2 / 5 := by
    rw [group_centered_sxy_eq mg2 (by grind), hxy2, hx2, hy2, hw2]; grind
  have hg3 : grpWithinSXY mg3 = 46 / 45 := by
    rw [group_centered_sxy_eq mg3 (by grind), hxy3, hx3, hy3, hw3]; grind
  have hWtot : partW matlachWeighted3Group = 21 / 8 := by
    simp only [hM, partW, hw1, hw2, hw3]; grind
  have hXtot : partX matlachWeighted3Group = 9 := by
    simp only [hM, partX, hx1, hx2, hx3]; grind
  have hYtot : partY matlachWeighted3Group = 229 / 5 := by
    simp only [hM, partY, hy1, hy2, hy3]; grind
  have hXYtot : partXY matlachWeighted3Group = 111 := by
    simp only [hM, partXY, hxy1, hxy2, hxy3]; grind
  have hGne : ∀ g ∈ matlachWeighted3Group, grpW g ≠ 0 := by
    intro g hg
    simp only [hM, List.mem_cons, List.not_mem_nil, or_false] at hg
    rcases hg with rfl | rfl | rfl <;> grind
  have hWit : sxyWithin matlachWeighted3Group = 2009 / 495 := by
    simp only [hM, sxyWithin, hg1, hg2, hg3]; grind
  have hTot : sxyTotal matlachWeighted3Group = -1611 / 35 := by
    rw [total_centered_sxy_eq matlachWeighted3Group (by grind), hXYtot, hXtot, hYtot, hWtot]; grind
  have hBet : sxyBetween matlachWeighted3Group = -173552 / 3465 := by
    have hdec := sxy_total_eq_between_plus_within matlachWeighted3Group (by grind) hGne
    grind
  have hShare : covBetween matlachWeighted3Group / covTotal matlachWeighted3Group = 173552 / 159489 := by
    unfold covBetween covTotal
    rw [hBet, hTot, hWtot]; grind
  refine ⟨?_, hWit, hBet, hTot, hShare, by rw [hShare]; grind⟩
  intro g hg
  simp only [hM, List.mem_cons, List.not_mem_nil, or_false] at hg
  rcases hg with rfl | rfl | rfl <;> grind

/-- Pure composition witness: unequal group sizes (3, 2), constant within-group y (SXY_within = 0). -/
def pureComposition2Group : List (List WeightedObs) :=
  [ [⟨1, 1, 280⟩, ⟨1, 2, 280⟩, ⟨1, 3, 280⟩],
    [⟨1, 5, 38⟩, ⟨1, 10, 38⟩] ]

/-- Theorem 12: Zero within-group covariance yields exact between-share = 1 and negative pooled SXY. -/
theorem zero_within_pure_composition_witness :
    sxyWithin pureComposition2Group = 0 ∧
    sxyTotal pureComposition2Group < 0 ∧
    sxyTotal pureComposition2Group = sxyBetween pureComposition2Group ∧
    covBetween pureComposition2Group / covTotal pureComposition2Group = 1 := by
  simp only [pureComposition2Group, sxyWithin, sxyBetween, sxyTotal, covBetween, covTotal,
    partSXYTotalAt, partSXYBetweenAt, partX, partY, partW, grpWithinSXY, grpCenteredSXY,
    grpX, grpY, grpW]
  grind


/-! ### Theorems 13-16: Symmetric Positive-Pooled Simpson Sign-Reversal -/

private theorem rat_pos_div_pos_ge_one (a b : Rat) (hb : 0 < b) (hab : b ≤ a) : 1 ≤ a / b := by
  have hbne : b ≠ 0 := by grind
  have hinv_pos : 0 < b⁻¹ := Rat.inv_pos.mpr hb
  have hsub : 0 ≤ a - b := by grind
  have h1 : 0 ≤ (a - b) * b⁻¹ := Rat.mul_nonneg hsub (by grind)
  have h2 : 0 ≤ a * b⁻¹ - b * b⁻¹ := by grind
  rw [Rat.mul_inv_cancel b hbne] at h2
  rw [Rat.div_def]
  grind

private theorem rat_pos_div_pos_gt_one (a b : Rat) (hb : 0 < b) (hab : b < a) : 1 < a / b := by
  have hbne : b ≠ 0 := by grind
  have hinv_pos : 0 < b⁻¹ := Rat.inv_pos.mpr hb
  have hsub : 0 < a - b := by grind
  have h1 : 0 < (a - b) * b⁻¹ := Rat.mul_pos hsub hinv_pos
  have h2 : 0 < a * b⁻¹ - b * b⁻¹ := by grind
  rw [Rat.mul_inv_cancel b hbne] at h2
  rw [Rat.div_def]
  grind

/-- Theorem 13: Necessary & sufficient condition for positive-pooled Simpson sign reversal. -/
theorem simpson_pos_sign_reversal_iff (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    0 < covTotal G ↔ -covWithin G < covBetween G := by
  rw [cov_total_eq_between_plus_within G hW hG]
  grind

/-- Theorem 14: Under non-positive within-group covariance, positive pooled covariance
    forces strictly positive between-group covariance of magnitude at least Cov_total. -/
theorem simpson_necessary_positive_between (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_nonpos : covWithin G ≤ 0) (htot_pos : 0 < covTotal G) :
    0 < covBetween G ∧ covTotal G ≤ covBetween G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  grind

/-- Theorem 15: Positive-pooled Simpson between-share bound (>= 1) when Cov_within <= 0 and Cov_total > 0. -/
theorem simpson_pos_between_share_ge_one (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_nonpos : covWithin G ≤ 0) (htot_pos : 0 < covTotal G) :
    1 ≤ covBetween G / covTotal G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  exact rat_pos_div_pos_ge_one (covBetween G) (covTotal G) htot_pos (by grind)

/-- Theorem 16: Strict positive-pooled Simpson between-share bound (> 1) when Cov_within < 0 and Cov_total > 0. -/
theorem simpson_pos_between_share_gt_one (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0)
    (hw_neg : covWithin G < 0) (htot_pos : 0 < covTotal G) :
    1 < covBetween G / covTotal G := by
  have hdec := cov_total_eq_between_plus_within G hW hG
  exact rat_pos_div_pos_gt_one (covBetween G) (covTotal G) htot_pos (by grind)

/-! ### Theorems 17-20: Universal Stratum-Centering Deconfounding Soundness -/

/-- Shift an observation (w, x, y) by (-mx, -my). -/
def shiftObs (mx my : Rat) (o : WeightedObs) : WeightedObs :=
  ⟨o.w, o.x - mx, o.y - my⟩

/-- Center a group around its own weighted centroid (grpX g / grpW g, grpY g / grpW g). -/
def centerGroup (g : List WeightedObs) : List WeightedObs :=
  g.map (shiftObs (grpX g / grpW g) (grpY g / grpW g))

/-- Stratum-centered partition matching select_simpson_safe_incumbent_stratum. -/
def centerPart (G : List (List WeightedObs)) : List (List WeightedObs) :=
  G.map centerGroup

private theorem grpW_shift (mx my : Rat) (g : List WeightedObs) :
    grpW (g.map (shiftObs mx my)) = grpW g := by
  induction g with
  | nil => rfl
  | cons o rest ih => simp [grpW, shiftObs, ih]

private theorem grpX_shift (mx my : Rat) (g : List WeightedObs) :
    grpX (g.map (shiftObs mx my)) = grpX g - mx * grpW g := by
  induction g with
  | nil => simp [grpX, grpW]; grind
  | cons o rest ih => simp [grpX, grpW, shiftObs, ih]; grind

private theorem grpY_shift (mx my : Rat) (g : List WeightedObs) :
    grpY (g.map (shiftObs mx my)) = grpY g - my * grpW g := by
  induction g with
  | nil => simp [grpY, grpW]; grind
  | cons o rest ih => simp [grpY, grpW, shiftObs, ih]; grind

private theorem grpXY_shift (mx my : Rat) (g : List WeightedObs) :
    grpXY (g.map (shiftObs mx my)) = grpCenteredSXY mx my g := by
  induction g with
  | nil => rfl
  | cons o rest ih => simp [grpXY, grpCenteredSXY, shiftObs, ih]

private theorem grpW_centerGroup (g : List WeightedObs) :
    grpW (centerGroup g) = grpW g :=
  grpW_shift _ _ g

private theorem grpX_centerGroup (g : List WeightedObs) (hw : grpW g ≠ 0) :
    grpX (centerGroup g) = 0 := by
  unfold centerGroup
  rw [grpX_shift, rat_div_mul_assoc, Rat.mul_comm (grpX g) (grpW g), ← rat_mul_div_assoc]
  have h1 : grpW g * (grpX g / grpW g) = grpX g := rat_mul_div_cancel (grpX g) (grpW g) hw
  rw [h1]; grind

private theorem grpY_centerGroup (g : List WeightedObs) (hw : grpW g ≠ 0) :
    grpY (centerGroup g) = 0 := by
  unfold centerGroup
  rw [grpY_shift, rat_div_mul_assoc, Rat.mul_comm (grpY g) (grpW g), ← rat_mul_div_assoc]
  have h1 : grpW g * (grpY g / grpW g) = grpY g := rat_mul_div_cancel (grpY g) (grpW g) hw
  rw [h1]; grind

private theorem grpWithinSXY_centerGroup (g : List WeightedObs) (hw : grpW g ≠ 0) :
    grpWithinSXY (centerGroup g) = grpWithinSXY g := by
  have hwc : grpW (centerGroup g) ≠ 0 := by rw [grpW_centerGroup]; exact hw
  rw [group_centered_sxy_eq (centerGroup g) hwc, grpX_centerGroup g hw, grpY_centerGroup g hw]
  have hxy : grpXY (centerGroup g) = grpWithinSXY g := by
    unfold centerGroup grpWithinSXY
    exact grpXY_shift _ _ g
  rw [hxy]
  have hz : (0 : Rat) * 0 / grpW (centerGroup g) = 0 := by rw [Rat.div_def]; grind
  rw [hz]; grind

private theorem partW_centerPart (G : List (List WeightedObs)) :
    partW (centerPart G) = partW G := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      unfold centerPart at ih ⊢
      simp only [List.map, partW, grpW_centerGroup, ih]

private theorem partX_centerPart (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    partX (centerPart G) = 0 := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      unfold centerPart at ih ⊢
      simp only [List.map, partX, grpX_centerGroup g hgw, ih hgs]; grind

private theorem partY_centerPart (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    partY (centerPart G) = 0 := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      unfold centerPart at ih ⊢
      simp only [List.map, partY, grpY_centerGroup g hgw, ih hgs]; grind

private theorem partBetweenCross_centerPart (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    partBetweenCross (centerPart G) = 0 := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      unfold centerPart at ih ⊢
      simp only [List.map, partBetweenCross, grpX_centerGroup g hgw, grpY_centerGroup g hgw, ih hgs]
      have hz : (0 : Rat) * 0 / grpW (centerGroup g) = 0 := by rw [Rat.div_def]; grind
      rw [hz]; grind

private theorem sxyWithin_centerPart (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyWithin (centerPart G) = sxyWithin G := by
  induction G with
  | nil => rfl
  | cons g gs ih =>
      have hgw : grpW g ≠ 0 := hG g (List.Mem.head gs)
      have hgs : ∀ g' ∈ gs, grpW g' ≠ 0 := fun g' hm => hG g' (List.Mem.tail g hm)
      unfold centerPart at ih ⊢
      simp only [List.map, sxyWithin, grpWithinSXY_centerGroup g hgw, ih hgs]

private theorem centerPart_grpW_ne_zero (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    ∀ g' ∈ centerPart G, grpW g' ≠ 0 := by
  intro g' hg'
  simp only [centerPart, List.mem_map] at hg'
  rcases hg' with ⟨g, hg, rfl⟩
  rw [grpW_centerGroup]
  exact hG g hg

/-- Theorem 17: Stratum centering preserves total weight and zeroes all partition centroids and between-cross terms. -/
theorem centerPart_zero_centroids (G : List (List WeightedObs)) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    partW (centerPart G) = partW G ∧
    partX (centerPart G) = 0 ∧
    partY (centerPart G) = 0 ∧
    partBetweenCross (centerPart G) = 0 :=
  ⟨partW_centerPart G, partX_centerPart G hG, partY_centerPart G hG, partBetweenCross_centerPart G hG⟩

/-- Theorem 18: Stratum centering annihilates between-group SXY and between-group covariance. -/
theorem centerPart_covBetween_eq_zero (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyBetween (centerPart G) = 0 ∧ covBetween (centerPart G) = 0 := by
  have hWc : partW (centerPart G) ≠ 0 := by rw [partW_centerPart]; exact hW
  have hGc := centerPart_grpW_ne_zero G hG
  have hsxy : sxyBetween (centerPart G) = 0 := by
    rw [between_centered_sxy_eq (centerPart G) hWc hGc,
        partBetweenCross_centerPart G hG, partX_centerPart G hG, partY_centerPart G hG]
    have hz : (0 : Rat) * 0 / partW (centerPart G) = 0 := by rw [Rat.div_def]; grind
    rw [hz]; grind
  refine ⟨hsxy, ?_⟩
  unfold covBetween
  rw [hsxy, Rat.div_def]; grind

/-- Theorem 19: Stratum centering preserves within-group covariance and makes pooled covariance equal to within-group covariance. -/
theorem centerPart_covTotal_eq_covWithin (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    sxyWithin (centerPart G) = sxyWithin G ∧
    covWithin (centerPart G) = covWithin G ∧
    covTotal (centerPart G) = covWithin G := by
  have hWc : partW (centerPart G) ≠ 0 := by rw [partW_centerPart]; exact hW
  have hGc := centerPart_grpW_ne_zero G hG
  have hsw : sxyWithin (centerPart G) = sxyWithin G := sxyWithin_centerPart G hG
  have hcw : covWithin (centerPart G) = covWithin G := by
    unfold covWithin
    rw [hsw, partW_centerPart]
  have hcb : covBetween (centerPart G) = 0 := (centerPart_covBetween_eq_zero G hW hG).2
  have hct : covTotal (centerPart G) = covWithin G := by
    rw [cov_total_eq_between_plus_within (centerPart G) hWc hGc, hcb, hcw]; grind
  exact ⟨hsw, hcw, hct⟩

/-- Theorem 20: Bidirectional Simpson sign reversal is algebraically impossible after stratum centering. -/
theorem centerPart_simpson_impossible (G : List (List WeightedObs))
    (hW : partW G ≠ 0) (hG : ∀ g ∈ G, grpW g ≠ 0) :
    ¬(0 ≤ covWithin (centerPart G) ∧ covTotal (centerPart G) < 0) ∧
    ¬(covWithin (centerPart G) ≤ 0 ∧ 0 < covTotal (centerPart G)) := by
  have ⟨_, hcw, hct⟩ := centerPart_covTotal_eq_covWithin G hW hG
  rw [hcw, hct]
  constructor <;> intro h <;> grind

#print axioms group_centered_sxy_eq
#print axioms total_centered_sxy_eq
#print axioms between_centered_sxy_eq
#print axioms sxy_total_eq_between_plus_within
#print axioms cov_total_eq_between_plus_within
#print axioms var_total_eq_between_plus_within
#print axioms simpson_sign_reversal_iff
#print axioms simpson_necessary_negative_between
#print axioms simpson_between_share_ge_one
#print axioms simpson_between_share_gt_one
#print axioms ols_slope_convex_decomposition
#print axioms simpson_slope_reversal_iff
#print axioms matlach_weighted_3group_simpson_witness
#print axioms zero_within_pure_composition_witness

#print axioms simpson_pos_sign_reversal_iff
#print axioms simpson_necessary_positive_between
#print axioms simpson_pos_between_share_ge_one
#print axioms simpson_pos_between_share_gt_one
#print axioms centerPart_zero_centroids
#print axioms centerPart_covBetween_eq_zero
#print axioms centerPart_covTotal_eq_covWithin
#print axioms centerPart_simpson_impossible

end Konu10GeneralWeightedSimpson
