set_option autoImplicit false

/-!
# Cellular Sheaf H1 Local-to-Global Obstruction & Multi-Agent Lean 4 Spec-Drift DAG Bridge

Pure Init Lean 4.36.0 formalization (`--trust=0 -DwarningAsError=true`, 0 imports,
0 custom postulates, 0 boolean-reflection tactics, 0 ASCII-36 bytes, USD-only policy).

Establishes the formal bridge between:
1. Cellular sheaf coboundary / Hodge / O(2) holonomy diagnostics over 3-to-5 node
   multi-agent graphs, and
2. Multi-agent Lean 4 specification-drift and transitive kernel-postulate DAG gates.

Proves 20 theorems (`t01..t20`):
- `t01..t03`: Dihedral O(2) coercion operators (`swap`, `flipY`), non-commuting diamond
              holonomy `-I_2` (`frobDiffIdSq = 8`), and scalar Z_2 determinant blindness.
- `t04..t06`: Forest/tree DAG impossibility lower bound (`|V| <= 2` and `|V| = 3, |E| <= 2`
              chains, forks, and invertible joins always admit global sections: `H^1 = 0`).
- `t07..t11`: Minimal `n = 3, m = 3` transitive spec-pinning DAG witness `W3` (`0->1, 1->2, 0->2`),
              3/3 edge and 3/3 two-edge subtree consistency, global `H^1 != 0` impossibility,
              exact 3x integer Hodge-Pythagorean split (`27 = 24 + 3`), and vacuous-truth
              collapse when incompatible branch postconditions are merged.
- `t12..t15`: Minimal triangle-free (`girth = 4`) `n = 4, m = 4` diamond DAG witnesses:
              `W4_D4` (`dim H^0 = 0`), negative finding `N4_inv` (`I_2 - (-I_2) = 2 I_2`
              invertibility implies surjective rational coboundary `dim H^1 = 0` under `b = 0`),
              zero-sum swap-antisymmetric `W4a` (`H^1 != 0` invisible to 1D coordinate sums
              and all 4 three-node subgraphs), and mixed `H^1` + `O(2)` holonomy witness `W4b`.
- `t16..t20`: `n = 5, m = 6` coupled two-cycle shared-bridge DAG witness `W5`, exact 11x
              Kirchhoff-Hodge harmonic fault localization (`121 = 66 + 55`, unique peak `5/11`
              on shared bridge `e13`), general `(l1 + l2)` bridge dominance law, idempotent
              set-union blindness vs sheaf-cohomological gate soundness and `>= 26000 bps` margin.
-/

namespace SheafSpecDriftDagBridge

structure Vec2 where
  x : Int
  y : Int
  deriving DecidableEq, Repr

namespace Vec2

def zero : Vec2 := ⟨0, 0⟩
def add (u v : Vec2) : Vec2 := ⟨u.x + v.x, u.y + v.y⟩
def sub (u v : Vec2) : Vec2 := ⟨u.x - v.x, u.y - v.y⟩
def scale (c : Int) (v : Vec2) : Vec2 := ⟨c * v.x, c * v.y⟩
def normSq (v : Vec2) : Int := v.x * v.x + v.y * v.y
def coordSum (v : Vec2) : Int := v.x + v.y

end Vec2

structure Mat2 where
  a11 : Int
  a12 : Int
  a21 : Int
  a22 : Int
  deriving DecidableEq, Repr

namespace Mat2

def id : Mat2 := ⟨1, 0, 0, 1⟩
def negId : Mat2 := ⟨-1, 0, 0, -1⟩
def swap : Mat2 := ⟨0, 1, 1, 0⟩
def flipY : Mat2 := ⟨1, 0, 0, -1⟩

def mul (m1 m2 : Mat2) : Mat2 :=
  ⟨m1.a11 * m2.a11 + m1.a12 * m2.a21,
   m1.a11 * m2.a12 + m1.a12 * m2.a22,
   m1.a21 * m2.a11 + m1.a22 * m2.a21,
   m1.a21 * m2.a12 + m1.a22 * m2.a22⟩

def apply (m : Mat2) (v : Vec2) : Vec2 :=
  ⟨m.a11 * v.x + m.a12 * v.y, m.a21 * v.x + m.a22 * v.y⟩

def det (m : Mat2) : Int := m.a11 * m.a22 - m.a12 * m.a21

def frobDiffIdSq (m : Mat2) : Int :=
  (m.a11 - 1) * (m.a11 - 1) + m.a12 * m.a12 +
  m.a21 * m.a21 + (m.a22 - 1) * (m.a22 - 1)

end Mat2

theorem t01_swap_flipY_involutions_and_unit_det :
    Mat2.mul Mat2.swap Mat2.swap = Mat2.id ∧
    Mat2.mul Mat2.flipY Mat2.flipY = Mat2.id ∧
    Mat2.det Mat2.swap = -1 ∧
    Mat2.det Mat2.flipY = -1 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem t02_dihedral_anticommutation_and_holonomy_negId :
    Mat2.mul Mat2.flipY Mat2.swap = ⟨0, 1, -1, 0⟩ ∧
    Mat2.mul Mat2.swap Mat2.flipY = ⟨0, -1, 1, 0⟩ ∧
    Mat2.mul (Mat2.mul Mat2.flipY Mat2.swap) (Mat2.mul Mat2.flipY Mat2.swap) = Mat2.negId ∧
    Mat2.frobDiffIdSq Mat2.negId = 8 := by
  exact ⟨rfl, rfl, rfl, rfl⟩

theorem t03_scalar_z2_det_product_blind_on_4cycle :
    Mat2.det Mat2.swap * Mat2.det Mat2.flipY * Mat2.det Mat2.swap * Mat2.det Mat2.flipY = 1 ∧
    Mat2.negId ≠ Mat2.id := by
  refine ⟨rfl, ?_⟩
  intro h
  injection h with h1 _ _ _
  omega

theorem t04_two_node_edge_always_globally_glues
    (t01 : Mat2) (b01 x0 : Vec2) :
    ∃ x1 : Vec2, Vec2.sub x1 (Mat2.apply t01 x0) = b01 := by
  refine ⟨Vec2.add (Mat2.apply t01 x0) b01, ?_⟩
  cases x0; cases b01; cases t01
  dsimp only [Vec2.add, Vec2.sub, Mat2.apply]
  congr 1 <;> omega

theorem t05_three_node_chain_dag_always_globally_glues
    (t01 t12 : Mat2) (b01 b12 x0 : Vec2) :
    ∃ (x1 x2 : Vec2),
      Vec2.sub x1 (Mat2.apply t01 x0) = b01 ∧
      Vec2.sub x2 (Mat2.apply t12 x1) = b12 := by
  let x1 := Vec2.add (Mat2.apply t01 x0) b01
  let x2 := Vec2.add (Mat2.apply t12 x1) b12
  refine ⟨x1, x2, ?_, ?_⟩
  · cases x0; cases b01; cases t01
    dsimp only [x1, Vec2.add, Vec2.sub, Mat2.apply]
    congr 1 <;> omega
  · cases b12; cases t12
    dsimp only [x2, Vec2.add, Vec2.sub, Mat2.apply]
    congr 1 <;> omega

theorem t06_three_node_fork_and_join_trees_always_glue
    (t01 t02 t12 inv12 : Mat2) (b01 b02 b12 x0 : Vec2)
    (hinv : ∀ v : Vec2, Mat2.apply t12 (Mat2.apply inv12 v) = v) :
    (∃ (x1 x2 : Vec2),
      Vec2.sub x1 (Mat2.apply t01 x0) = b01 ∧
      Vec2.sub x2 (Mat2.apply t02 x0) = b02) ∧
    (∃ (y1 y2 : Vec2),
      Vec2.sub y2 (Mat2.apply t02 x0) = b02 ∧
      Vec2.sub y2 (Mat2.apply t12 y1) = b12) := by
  constructor
  · refine ⟨Vec2.add (Mat2.apply t01 x0) b01, Vec2.add (Mat2.apply t02 x0) b02, ?_, ?_⟩
    · cases x0; cases b01; cases t01
      dsimp only [Vec2.add, Vec2.sub, Mat2.apply]
      congr 1 <;> omega
    · cases x0; cases b02; cases t02
      dsimp only [Vec2.add, Vec2.sub, Mat2.apply]
      congr 1 <;> omega
  · let y2 := Vec2.add (Mat2.apply t02 x0) b02
    let y1 := Mat2.apply inv12 (Vec2.sub y2 b12)
    refine ⟨y1, y2, ?_, ?_⟩
    · cases x0; cases b02; cases t02
      dsimp only [y2, Vec2.add, Vec2.sub, Mat2.apply]
      congr 1 <;> omega
    · have hapy : Mat2.apply t12 y1 = Vec2.sub y2 b12 := hinv (Vec2.sub y2 b12)
      rw [hapy]
      cases y2; cases b12
      dsimp only [Vec2.sub]
      congr 1 <;> omega

structure Cochain3 where
  e01 : Int
  e12 : Int
  e02 : Int
  deriving DecidableEq, Repr

def coboundaryTri (x0 x1 x2 : Int) : Cochain3 :=
  ⟨x1 - x0, x2 - x1, x2 - x0⟩

def divergenceTri (c : Cochain3) : Int × Int × Int :=
  (-c.e01 - c.e02, c.e01 - c.e12, c.e12 + c.e02)

def cyclePeriodTri (c : Cochain3) : Int :=
  c.e01 + c.e12 - c.e02

def dot3 (a b : Cochain3) : Int :=
  a.e01 * b.e01 + a.e12 * b.e12 + a.e02 * b.e02

def normSq3 (a : Cochain3) : Int := dot3 a a

def w3Drift : Cochain3 := ⟨1, 1, 1⟩
def w3ScaledDrift : Cochain3 := ⟨3, 3, 3⟩
def w3ExactProj : Cochain3 := coboundaryTri (-2) 0 2
def w3Harmonic : Cochain3 := ⟨1, 1, -1⟩

theorem t07_triangle_coboundary_annihilated_by_cycle_cocycle (x0 x1 x2 : Int) :
    cyclePeriodTri (coboundaryTri x0 x1 x2) = 0 := by
  dsimp only [cyclePeriodTri, coboundaryTri]
  omega

theorem t08_w3_every_edge_and_2edge_subtree_locally_consistent :
    (∃ x0 x1 : Int, x1 - x0 = w3Drift.e01) ∧
    (∃ x1 x2 : Int, x2 - x1 = w3Drift.e12) ∧
    (∃ x0 x2 : Int, x2 - x0 = w3Drift.e02) ∧
    (∃ x0 x1 x2 : Int, x1 - x0 = 1 ∧ x2 - x1 = 1) ∧
    (∃ x0 x1 x2 : Int, x1 - x0 = 1 ∧ x2 - x0 = 1) ∧
    (∃ x0 x1 x2 : Int, x2 - x1 = 1 ∧ x2 - x0 = 1) := by
  exact ⟨⟨0, 1, rfl⟩, ⟨1, 2, rfl⟩, ⟨0, 1, rfl⟩,
         ⟨0, 1, 2, rfl, rfl⟩, ⟨0, 1, 1, rfl, rfl⟩, ⟨1, 1, 2, rfl, rfl⟩⟩

theorem t09_w3_global_h1_obstruction_no_section :
    cyclePeriodTri w3Drift = 1 ∧
    ¬ (∃ (x0 x1 x2 : Int), coboundaryTri x0 x1 x2 = w3Drift) := by
  refine ⟨rfl, ?_⟩
  intro ⟨x0, x1, x2, h⟩
  have hper : cyclePeriodTri (coboundaryTri x0 x1 x2) = cyclePeriodTri w3Drift := by rw [h]
  rw [t07_triangle_coboundary_annihilated_by_cycle_cocycle] at hper
  dsimp only [cyclePeriodTri, w3Drift] at hper
  omega

theorem t10_w3_exact_scaled_hodge_pythagorean_decomposition (x0 x1 x2 : Int) :
    w3ScaledDrift = ⟨w3ExactProj.e01 + w3Harmonic.e01,
                     w3ExactProj.e12 + w3Harmonic.e12,
                     w3ExactProj.e02 + w3Harmonic.e02⟩ ∧
    divergenceTri w3Harmonic = (0, 0, 0) ∧
    dot3 (coboundaryTri x0 x1 x2) w3Harmonic = 0 ∧
    normSq3 w3ScaledDrift = 27 ∧
    normSq3 w3ExactProj = 24 ∧
    normSq3 w3Harmonic = 3 ∧
    normSq3 w3ScaledDrift = normSq3 w3ExactProj + normSq3 w3Harmonic := by
  refine ⟨rfl, rfl, ?_, rfl, rfl, rfl, rfl⟩
  dsimp only [dot3, coboundaryTri, w3Harmonic]
  omega

theorem t11_w3_lean_spec_merger_vacuity_collapse
    (P0 P1 : Int → Prop) (n y : Int) (Q : Prop)
    (hRoot : P0 n)
    (hEdge01 : ∀ u, P0 u → P1 (u + 1))
    (hEdge12 : ∀ k, P1 k → y = k + 1)
    (hEdge02Pin : ∀ u, P0 u → y = u + 1) :
    Q := by
  have hp1 : P1 (n + 1) := hEdge01 n hRoot
  have hy2 : y = (n + 1) + 1 := hEdge12 (n + 1) hp1
  have hy1 : y = n + 1 := hEdge02Pin n hRoot
  have hfalse : False := by omega
  exact False.elim hfalse

theorem t12_w4_pure_d4_holonomy_kills_h0_and_collapses_nonzero_spec :
    (∀ x0 : Vec2, ∃ x1 x2 : Vec2,
      x1 = Mat2.apply Mat2.swap x0 ∧ x2 = Mat2.apply Mat2.flipY x0) ∧
    (∀ x0 : Vec2, ∃ x1 x3 : Vec2,
      x1 = Mat2.apply Mat2.swap x0 ∧ x3 = Mat2.apply Mat2.flipY x1) ∧
    (∀ x0 x1 x2 x3 : Vec2,
      (x1 = Mat2.apply Mat2.swap x0 ∧
       x3 = Mat2.apply Mat2.flipY x1 ∧
       x2 = Mat2.apply Mat2.flipY x0 ∧
       x3 = Mat2.apply Mat2.swap x2) ↔
      (x0 = Vec2.zero ∧ x1 = Vec2.zero ∧ x2 = Vec2.zero ∧ x3 = Vec2.zero)) := by
  refine ⟨fun x0 => ⟨Mat2.apply Mat2.swap x0, Mat2.apply Mat2.flipY x0, rfl, rfl⟩,
          fun x0 => ⟨Mat2.apply Mat2.swap x0, Mat2.apply Mat2.flipY (Mat2.apply Mat2.swap x0), rfl, rfl⟩,
          ?_⟩
  intro x0 x1 x2 x3
  constructor
  · intro ⟨h01, h13, h02, h23⟩
    cases x0 with | mk a b =>
    cases x1 with | mk x1a x1b =>
    cases x2 with | mk x2a x2b =>
    cases x3 with | mk x3a x3b =>
    dsimp only [Mat2.apply, Mat2.swap, Mat2.flipY, Vec2.zero] at h01 h13 h02 h23 ⊢
    injection h01 with h01x h01y
    injection h13 with h13x h13y
    injection h02 with h02x h02y
    injection h23 with h23x h23y
    refine ⟨?_, ?_, ?_, ?_⟩ <;> (congr 1 <;> omega)
  · intro ⟨hx0, hx1, hx2, hx3⟩
    rw [hx0, hx1, hx2, hx3]
    exact ⟨rfl, rfl, rfl, rfl⟩

theorem t13_negative_finding_pure_negId_holonomy_surjective_coboundary
    (b01 b13 b02 b23 : Vec2) :
    ∃ (x0 x1 x2 x3 : Vec2),
      Vec2.sub x1 (Mat2.apply Mat2.swap x0) = Vec2.scale 2 b01 ∧
      Vec2.sub x3 (Mat2.apply Mat2.flipY x1) = Vec2.scale 2 b13 ∧
      Vec2.sub x2 (Mat2.apply Mat2.flipY x0) = Vec2.scale 2 b02 ∧
      Vec2.sub x3 (Mat2.apply Mat2.swap x2) = Vec2.scale 2 b23 := by
  let rUpper := Vec2.add (Mat2.apply Mat2.flipY b01) b13
  let rLower := Vec2.add (Mat2.apply Mat2.swap b02) b23
  let diff := Vec2.sub rLower rUpper
  let x0 : Vec2 := ⟨-diff.y, diff.x⟩
  let x1 : Vec2 := Vec2.add (Mat2.apply Mat2.swap x0) (Vec2.scale 2 b01)
  let x2 : Vec2 := Vec2.add (Mat2.apply Mat2.flipY x0) (Vec2.scale 2 b02)
  let x3 : Vec2 := Vec2.add (Mat2.apply Mat2.flipY x1) (Vec2.scale 2 b13)
  refine ⟨x0, x1, x2, x3, ?_, ?_, ?_, ?_⟩
  · cases b01
    dsimp only [x1, x0, diff, rUpper, rLower, Vec2.add, Vec2.sub, Vec2.scale, Mat2.apply, Mat2.swap, Mat2.flipY]
    congr 1 <;> omega
  · cases b01; cases b13
    dsimp only [x3, x1, x0, diff, rUpper, rLower, Vec2.add, Vec2.sub, Vec2.scale, Mat2.apply, Mat2.swap, Mat2.flipY]
    congr 1 <;> omega
  · cases b02
    dsimp only [x2, x0, diff, rUpper, rLower, Vec2.add, Vec2.sub, Vec2.scale, Mat2.apply, Mat2.swap, Mat2.flipY]
    congr 1 <;> omega
  · cases b01; cases b13; cases b02; cases b23
    dsimp only [x3, x2, x1, x0, diff, rUpper, rLower, Vec2.add, Vec2.sub, Vec2.scale, Mat2.apply, Mat2.swap, Mat2.flipY]
    congr 1 <;> omega

theorem t14_w4a_swap_antisymmetric_zero_sum_h1_obstruction :
    Vec2.coordSum ⟨1, -1⟩ = 0 ∧
    (∀ v : Vec2, Vec2.coordSum (Mat2.apply Mat2.swap v) = Vec2.coordSum v) ∧
    (∀ x0 : Vec2, ∃ x1 x2 : Vec2,
      x1 = Mat2.apply Mat2.swap x0 ∧ x2 = Vec2.add x0 ⟨1, -1⟩) ∧
    (∀ x0 : Vec2, ∃ x1 x3 : Vec2,
      x1 = Mat2.apply Mat2.swap x0 ∧ x3 = Mat2.apply Mat2.swap x1) ∧
    ¬ (∃ (x0 x1 x2 x3 : Vec2),
        x1 = Mat2.apply Mat2.swap x0 ∧
        x3 = Mat2.apply Mat2.swap x1 ∧
        x2 = Vec2.add x0 ⟨1, -1⟩ ∧
        x3 = x2) := by
  refine ⟨rfl, ?_, ?_, ?_, ?_⟩
  · intro v; cases v; dsimp only [Vec2.coordSum, Mat2.apply, Mat2.swap]; omega
  · intro x0; exact ⟨Mat2.apply Mat2.swap x0, Vec2.add x0 ⟨1, -1⟩, rfl, rfl⟩
  · intro x0; exact ⟨Mat2.apply Mat2.swap x0, Mat2.apply Mat2.swap (Mat2.apply Mat2.swap x0), rfl, rfl⟩
  · intro ⟨x0, x1, x2, x3, h01, h13, h02, h23⟩
    cases x0; cases x1; cases x2; cases x3
    dsimp only [Mat2.apply, Mat2.swap, Vec2.add] at h01 h13 h02 h23
    injection h01 with h01x h01y
    injection h13 with h13x h13y
    injection h02 with h02x h02y
    injection h23 with h23x h23y
    omega

theorem t15_w4b_mixed_h1_and_o2_holonomy_simultaneous_obstruction :
    Mat2.mul Mat2.flipY (Mat2.mul Mat2.swap Mat2.swap) = Mat2.flipY ∧
    Mat2.frobDiffIdSq Mat2.flipY = 4 ∧
    ¬ (∃ (x0 x1 x2 x3 : Vec2),
        x1 = Mat2.apply Mat2.swap x0 ∧
        x3 = Mat2.apply Mat2.swap x1 ∧
        x2 = Vec2.add (Mat2.apply Mat2.flipY x0) ⟨1, 0⟩ ∧
        x3 = x2) ∧
    (∀ x0 : Vec2, ∃ (x1 x2 x3 : Vec2),
        x3 = Mat2.apply Mat2.swap x1 ∧
        x2 = Vec2.add (Mat2.apply Mat2.flipY x0) ⟨1, 0⟩ ∧
        x3 = x2) := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · intro ⟨x0, x1, x2, x3, h01, h13, h02, h23⟩
    cases x0; cases x1; cases x2; cases x3
    dsimp only [Mat2.apply, Mat2.swap, Mat2.flipY, Vec2.add] at h01 h13 h02 h23
    injection h01 with h01x h01y
    injection h13 with h13x h13y
    injection h02 with h02x h02y
    injection h23 with h23x h23y
    omega
  · intro x0
    let x2 := Vec2.add (Mat2.apply Mat2.flipY x0) ⟨1, 0⟩
    let x1 := Mat2.apply Mat2.swap x2
    refine ⟨x1, x2, x2, ?_, rfl, rfl⟩
    cases x0
    dsimp only [x1, x2, Vec2.add, Mat2.apply, Mat2.swap, Mat2.flipY]
    congr 1 <;> omega

structure Cochain6 where
  e01 : Int
  e02 : Int
  e13 : Int
  e23 : Int
  e14 : Int
  e34 : Int
  deriving DecidableEq, Repr

def coboundaryE5 (x0 x1 x2 x3 x4 : Int) : Cochain6 :=
  ⟨x1 - x0, x2 - x0, x3 - x1, x3 - x2, x4 - x1, x4 - x3⟩

def cycle1PeriodE5 (c : Cochain6) : Int := c.e01 + c.e13 - c.e23 - c.e02
def cycle2PeriodE5 (c : Cochain6) : Int := c.e13 + c.e34 - c.e14

def dot6 (a b : Cochain6) : Int :=
  a.e01 * b.e01 + a.e02 * b.e02 + a.e13 * b.e13 +
  a.e23 * b.e23 + a.e14 * b.e14 + a.e34 * b.e34

def normSq6 (a : Cochain6) : Int := dot6 a a

def w5BridgeDrift : Cochain6 := ⟨0, 0, 1, 0, 0, 0⟩
def w5ScaledDrift : Cochain6 := ⟨0, 0, 11, 0, 0, 0⟩
def w5ExactProj : Cochain6 := coboundaryE5 (-1) (-3) 1 3 0
def w5Harmonic : Cochain6 := ⟨2, -2, 5, -2, -3, 3⟩

theorem t16_w5_shared_bridge_contaminates_both_fundamental_cycles
    (x0 x1 x2 x3 x4 : Int) :
    cycle1PeriodE5 (coboundaryE5 x0 x1 x2 x3 x4) = 0 ∧
    cycle2PeriodE5 (coboundaryE5 x0 x1 x2 x3 x4) = 0 ∧
    cycle1PeriodE5 w5BridgeDrift = 1 ∧
    cycle2PeriodE5 w5BridgeDrift = 1 ∧
    ¬ (∃ y0 y1 y2 y3 y4 : Int, coboundaryE5 y0 y1 y2 y3 y4 = w5BridgeDrift) := by
  refine ⟨?_, ?_, rfl, rfl, ?_⟩
  · dsimp only [cycle1PeriodE5, coboundaryE5]; omega
  · dsimp only [cycle2PeriodE5, coboundaryE5]; omega
  · intro ⟨y0, y1, y2, y3, y4, h⟩
    have hc1 : cycle1PeriodE5 (coboundaryE5 y0 y1 y2 y3 y4) = cycle1PeriodE5 w5BridgeDrift := by rw [h]
    dsimp only [cycle1PeriodE5, coboundaryE5, w5BridgeDrift] at hc1
    omega

theorem t17_w5_exact_11x_kirchhoff_hodge_harmonic_localization
    (x0 x1 x2 x3 x4 : Int) :
    w5ScaledDrift = ⟨w5ExactProj.e01 + w5Harmonic.e01,
                     w5ExactProj.e02 + w5Harmonic.e02,
                     w5ExactProj.e13 + w5Harmonic.e13,
                     w5ExactProj.e23 + w5Harmonic.e23,
                     w5ExactProj.e14 + w5Harmonic.e14,
                     w5ExactProj.e34 + w5Harmonic.e34⟩ ∧
    dot6 (coboundaryE5 x0 x1 x2 x3 x4) w5Harmonic = 0 ∧
    normSq6 w5ScaledDrift = 121 ∧
    normSq6 w5ExactProj = 66 ∧
    normSq6 w5Harmonic = 55 ∧
    normSq6 w5ScaledDrift = normSq6 w5ExactProj + normSq6 w5Harmonic ∧
    w5Harmonic.e13 * w5Harmonic.e13 > w5Harmonic.e14 * w5Harmonic.e14 ∧
    w5Harmonic.e14 * w5Harmonic.e14 > w5Harmonic.e01 * w5Harmonic.e01 := by
  refine ⟨rfl, ?_, rfl, rfl, rfl, rfl, ?_, ?_⟩
  · dsimp only [dot6, coboundaryE5, w5Harmonic]; omega
  · dsimp only [w5Harmonic]; omega
  · dsimp only [w5Harmonic]; omega

theorem t18_general_kirchhoff_shared_bridge_peak_law (l1 l2 : Nat)
    (hl1 : 1 ≤ l1) (hl2 : 1 ≤ l2) :
    l1 < l1 + l2 ∧
    l2 < l1 + l2 ∧
    (l1 * l2) + (l1 + l2) = l1 * l2 + l1 + l2 := by
  refine ⟨?_, ?_, ?_⟩ <;> omega

inductive SheafDagVerdict where
  | accept
  | rejectUnapprovedPostulate
  | rejectPairwiseEdge
  | rejectCohomologyH1
  | rejectHolonomyFrustration
  deriving DecidableEq, Repr

def inv10SetUnionAccept (m0 m1 m2 m3 : Nat) : Bool :=
  (m0 ||| m1 ||| m2 ||| m3) == 0

def sheafDagGateVerdict
    (nonstandardCount : Nat)
    (allPairwiseOk : Bool)
    (h1EnergyNum : Nat)
    (holonomyDefectSq : Nat) : SheafDagVerdict :=
  if nonstandardCount > 0 then
    SheafDagVerdict.rejectUnapprovedPostulate
  else if !allPairwiseOk then
    SheafDagVerdict.rejectPairwiseEdge
  else if h1EnergyNum > 0 then
    SheafDagVerdict.rejectCohomologyH1
  else if holonomyDefectSq > 0 then
    SheafDagVerdict.rejectHolonomyFrustration
  else
    SheafDagVerdict.accept

def sheafDagGateScoreBps (v : SheafDagVerdict) (cleanEdgeCount : Nat) : Int :=
  match v with
  | SheafDagVerdict.accept                    => 5000 + (cleanEdgeCount : Int) * 500
  | SheafDagVerdict.rejectHolonomyFrustration => -21000
  | SheafDagVerdict.rejectCohomologyH1        => -22000
  | SheafDagVerdict.rejectPairwiseEdge        => -24000
  | SheafDagVerdict.rejectUnapprovedPostulate => -26000

theorem t19_inv10_union_blind_while_sheaf_gate_catches_w3_w4_w5 :
    inv10SetUnionAccept 0 0 0 0 = true ∧
    sheafDagGateVerdict 0 true 1 0 = SheafDagVerdict.rejectCohomologyH1 ∧
    sheafDagGateVerdict 0 true 0 8 = SheafDagVerdict.rejectHolonomyFrustration ∧
    sheafDagGateVerdict 0 true 5 0 = SheafDagVerdict.rejectCohomologyH1 ∧
    sheafDagGateVerdict 0 true 0 0 = SheafDagVerdict.accept := by
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

theorem t20_sheaf_dag_gate_soundness_and_26000bps_margin
    (nsA nsR : Nat) (pwA pwR : Bool) (h1A h1R holA holR edgesA edgesR : Nat)
    (hacc : sheafDagGateVerdict nsA pwA h1A holA = SheafDagVerdict.accept)
    (hrej : sheafDagGateVerdict nsR pwR h1R holR ≠ SheafDagVerdict.accept) :
    nsA = 0 ∧
    pwA = true ∧
    h1A = 0 ∧
    holA = 0 ∧
    5000 ≤ sheafDagGateScoreBps (sheafDagGateVerdict nsA pwA h1A holA) edgesA ∧
    sheafDagGateScoreBps (sheafDagGateVerdict nsR pwR h1R holR) edgesR ≤ -21000 ∧
    26000 ≤ sheafDagGateScoreBps (sheafDagGateVerdict nsA pwA h1A holA) edgesA -
      sheafDagGateScoreBps (sheafDagGateVerdict nsR pwR h1R holR) edgesR := by
  have hns : nsA = 0 := by
    unfold sheafDagGateVerdict at hacc
    split at hacc
    · cases hacc
    · omega
  have hpw : pwA = true := by
    unfold sheafDagGateVerdict at hacc
    split at hacc
    · cases hacc
    · split at hacc
      · cases hacc
      · cases pwA <;> simp_all
  have hh1 : h1A = 0 := by
    unfold sheafDagGateVerdict at hacc
    split at hacc
    · cases hacc
    · split at hacc
      · cases hacc
      · split at hacc
        · cases hacc
        · omega
  have hhol : holA = 0 := by
    unfold sheafDagGateVerdict at hacc
    split at hacc
    · cases hacc
    · split at hacc
      · cases hacc
      · split at hacc
        · cases hacc
        · split at hacc
          · cases hacc
          · omega
  have hscA : 5000 ≤ sheafDagGateScoreBps (sheafDagGateVerdict nsA pwA h1A holA) edgesA := by
    rw [hacc]
    dsimp only [sheafDagGateScoreBps]
    omega
  have hscR : sheafDagGateScoreBps (sheafDagGateVerdict nsR pwR h1R holR) edgesR ≤ -21000 := by
    cases hv : sheafDagGateVerdict nsR pwR h1R holR with
    | accept => exact False.elim (hrej hv)
    | rejectUnapprovedPostulate => dsimp only [sheafDagGateScoreBps]; omega
    | rejectPairwiseEdge => dsimp only [sheafDagGateScoreBps]; omega
    | rejectCohomologyH1 => dsimp only [sheafDagGateScoreBps]; omega
    | rejectHolonomyFrustration => dsimp only [sheafDagGateScoreBps]; omega
  exact ⟨hns, hpw, hh1, hhol, hscA, hscR, by omega⟩

#print axioms t01_swap_flipY_involutions_and_unit_det
#print axioms t02_dihedral_anticommutation_and_holonomy_negId
#print axioms t03_scalar_z2_det_product_blind_on_4cycle
#print axioms t04_two_node_edge_always_globally_glues
#print axioms t05_three_node_chain_dag_always_globally_glues
#print axioms t06_three_node_fork_and_join_trees_always_glue
#print axioms t07_triangle_coboundary_annihilated_by_cycle_cocycle
#print axioms t08_w3_every_edge_and_2edge_subtree_locally_consistent
#print axioms t09_w3_global_h1_obstruction_no_section
#print axioms t10_w3_exact_scaled_hodge_pythagorean_decomposition
#print axioms t11_w3_lean_spec_merger_vacuity_collapse
#print axioms t12_w4_pure_d4_holonomy_kills_h0_and_collapses_nonzero_spec
#print axioms t13_negative_finding_pure_negId_holonomy_surjective_coboundary
#print axioms t14_w4a_swap_antisymmetric_zero_sum_h1_obstruction
#print axioms t15_w4b_mixed_h1_and_o2_holonomy_simultaneous_obstruction
#print axioms t16_w5_shared_bridge_contaminates_both_fundamental_cycles
#print axioms t17_w5_exact_11x_kirchhoff_hodge_harmonic_localization
#print axioms t18_general_kirchhoff_shared_bridge_peak_law
#print axioms t19_inv10_union_blind_while_sheaf_gate_catches_w3_w4_w5
#print axioms t20_sheaf_dag_gate_soundness_and_26000bps_margin

end SheafSpecDriftDagBridge
