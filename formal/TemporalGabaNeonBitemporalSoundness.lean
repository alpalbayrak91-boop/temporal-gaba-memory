/-
  File: formal/TemporalGabaNeonBitemporalSoundness.lean
  Package: temporal-gaba-memory (Neon Serverless pgvector Bi-Temporal Backend)

  Pure Lean 4 (`Init` only, zero external dependencies, zero `sorryAx`,
  zero `native_decide`, zero custom axioms) proving core soundness properties of
  the Neon Serverless PostgreSQL 17 `pgvector` bi-temporal ledger:
    1. Half-open valid-time `[vf, vu)` split disjointness & exact conservation
       (both bounded and unbounded `[oldLo, +infinity)`).
    2. 2D `asOf` point-query uniqueness under the GiST non-overlapping invariant.
    3. Zero future-transaction (`txFrom > txAt`) leakage across appends and closures.
    4. Copy-on-write branch forking (`forkBranch`) snapshot parity & bi-directional
       parent/child write non-interference (`fork_isolation`).
    5. Partial HNSW index predicate (`WHERE tx_until IS NULL`) live soundness and
       tombstone exclusion.
    6. PgBouncer transaction-mode (`prepare_threshold = none`) stateless retry
       idempotency and secrecy/integrity lattice monotonicity.

  Verify standalone:
    lean --trust=0 -DwarningAsError=true formal/TemporalGabaNeonBitemporalSoundness.lean
-/

namespace TemporalGabaMemory.NeonBitemporal

/-! ## Section 1: Half-Open Intervals & Split Conservation -/

/-- Half-open temporal interval membership `t in [lo, hi)` where `none` means `+infinity`. -/
def inHalfOpen (lo : Nat) (hi : Option Nat) (t : Nat) : Bool :=
  decide (lo ≤ t) &&
  match hi with
  | none   => true
  | some u => decide (t < u)

/-- Half-open interval overlap predicate for `[aLo, aHi)` and `[bLo, bHi)`. -/
def halfOpenOverlaps (aLo : Nat) (aHi : Option Nat) (bLo : Nat) (bHi : Option Nat) : Prop :=
  ∃ t : Nat, inHalfOpen aLo aHi t = true ∧ inHalfOpen bLo bHi t = true

/-- Theorem 1: Left residual `[oldLo, vf)` and middle revision `[vf, vu)` are disjoint. -/
theorem halfOpen_left_mid_disjoint
    (oldLo vf : Nat) (vu : Option Nat) (t : Nat) :
    ¬ (inHalfOpen oldLo (some vf) t = true ∧ inHalfOpen vf vu t = true) := by
  intro h
  rcases h with ⟨hL, hM⟩
  unfold inHalfOpen at hL hM
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL hM
  exact Nat.not_lt_of_ge hM.1 hL.2

/-- Theorem 2: Middle revision `[vf, vu)` and right residual `[vu, oldHi)` are disjoint. -/
theorem halfOpen_mid_right_disjoint
    (vf vu : Nat) (oldHi : Option Nat) (t : Nat) :
    ¬ (inHalfOpen vf (some vu) t = true ∧ inHalfOpen vu oldHi t = true) := by
  intro h
  rcases h with ⟨hM, hR⟩
  unfold inHalfOpen at hM hR
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hM hR
  exact Nat.not_lt_of_ge hR.1 hM.2

/-- Theorem 3: Left residual `[oldLo, vf)` and right residual `[vu, oldHi)` are disjoint when `vf <= vu`. -/
theorem halfOpen_left_right_disjoint
    (oldLo vf vu : Nat) (oldHi : Option Nat) (hOrder : vf ≤ vu) (t : Nat) :
    ¬ (inHalfOpen oldLo (some vf) t = true ∧ inHalfOpen vu oldHi t = true) := by
  intro h
  rcases h with ⟨hL, hR⟩
  unfold inHalfOpen at hL hR
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hL hR
  exact Nat.not_lt_of_ge (Nat.le_trans hOrder hR.1) hL.2

/-- Theorem 4: Exact bounded 3-way Allen split interval conservation (zero gap, zero bloat). -/
theorem halfOpen_split_exact_conservation
    (oldLo vf vu oldHi t : Nat)
    (h1 : oldLo ≤ vf) (h2 : vf < vu) (h3 : vu ≤ oldHi) :
    inHalfOpen oldLo (some oldHi) t = true ↔
      inHalfOpen oldLo (some vf) t = true ∨
      inHalfOpen vf (some vu) t = true ∨
      inHalfOpen vu (some oldHi) t = true := by
  unfold inHalfOpen
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro ⟨hLo, hHi⟩
    by_cases hLtVf : t < vf
    · exact Or.inl ⟨hLo, hLtVf⟩
    · have hGeVf : vf ≤ t := Nat.le_of_not_lt hLtVf
      by_cases hLtVu : t < vu
      · exact Or.inr (Or.inl ⟨hGeVf, hLtVu⟩)
      · exact Or.inr (Or.inr ⟨Nat.le_of_not_lt hLtVu, hHi⟩)
  · intro hCases
    rcases hCases with ⟨hLo, hLtVf⟩ | ⟨hGeVf, hLtVu⟩ | ⟨hGeVu, hHi⟩
    · exact ⟨hLo, Nat.lt_of_lt_of_le hLtVf (Nat.le_trans (Nat.le_of_lt h2) h3)⟩
    · exact ⟨Nat.le_trans h1 hGeVf, Nat.lt_of_lt_of_le hLtVu h3⟩
    · exact ⟨Nat.le_trans (Nat.le_trans h1 (Nat.le_of_lt h2)) hGeVu, hHi⟩

/-- Theorem 5: Exact unbounded 3-way Allen split conservation over `[oldLo, +infinity)`. -/
theorem halfOpen_split_unbounded_conservation
    (oldLo vf vu t : Nat) (h1 : oldLo ≤ vf) (h2 : vf < vu) :
    inHalfOpen oldLo none t = true ↔
      inHalfOpen oldLo (some vf) t = true ∨
      inHalfOpen vf (some vu) t = true ∨
      inHalfOpen vu none t = true := by
  unfold inHalfOpen
  simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.and_true]
  constructor
  · intro hLo
    by_cases hLtVf : t < vf
    · exact Or.inl ⟨hLo, hLtVf⟩
    · have hGeVf : vf ≤ t := Nat.le_of_not_lt hLtVf
      by_cases hLtVu : t < vu
      · exact Or.inr (Or.inl ⟨hGeVf, hLtVu⟩)
      · exact Or.inr (Or.inr (Nat.le_of_not_lt hLtVu))
  · intro hCases
    rcases hCases with ⟨hLo, _⟩ | ⟨hGeVf, _⟩ | hGeVu
    · exact hLo
    · exact Nat.le_trans h1 hGeVf
    · exact Nat.le_trans (Nat.le_trans h1 (Nat.le_of_lt h2)) hGeVu

/-! ## Section 2: Bi-Temporal Ledger, `asOf` Uniqueness & Zero Future Leakage -/

/-- Row representation matching `episodes_bitemporal` in `sql/001_neon_bitemporal_pgvector.sql`. -/
structure NeonRow where
  episodeId      : Nat
  branchId       : Nat
  subjectKey     : Nat
  validFrom      : Nat
  validUntil     : Option Nat
  txFrom         : Nat
  txUntil        : Option Nat
  payload        : Nat
  secrecyMask    : Nat
  integrityLevel : Nat
  deriving DecidableEq, Repr

/-- Observable point-in-time snapshot fact (independent of future `txUntil` close timestamp). -/
structure NeonSnapshotFact where
  episodeId      : Nat
  branchId       : Nat
  subjectKey     : Nat
  validFrom      : Nat
  validUntil     : Option Nat
  txFrom         : Nat
  payload        : Nat
  secrecyMask    : Nat
  integrityLevel : Nat
  deriving DecidableEq, Repr

def toSnapshotFact (r : NeonRow) : NeonSnapshotFact :=
  ⟨r.episodeId, r.branchId, r.subjectKey, r.validFrom, r.validUntil, r.txFrom,
   r.payload, r.secrecyMask, r.integrityLevel⟩

def visibleTx (r : NeonRow) (txAt : Nat) : Bool :=
  inHalfOpen r.txFrom r.txUntil txAt

def visible2D (r : NeonRow) (branchId subjectKey validAt txAt : Nat) : Bool :=
  decide (r.branchId = branchId) &&
  decide (r.subjectKey = subjectKey) &&
  inHalfOpen r.validFrom r.validUntil validAt &&
  visibleTx r txAt

/-- 2D SQL:2011 point-in-time query over `(branch, subject, validAt, txAt)`. -/
def queryAsOf (db : List NeonRow) (branchId subjectKey validAt txAt : Nat) : List NeonSnapshotFact :=
  match db with
  | [] => []
  | r :: rs =>
    if visible2D r branchId subjectKey validAt txAt then
      toSnapshotFact r :: queryAsOf rs branchId subjectKey validAt txAt
    else
      queryAsOf rs branchId subjectKey validAt txAt

/-- Branch-wide `asOf` uniqueness invariant: any two distinct rows visible at `(branch, subj, v, t)` cannot both match. -/
def PairwiseDisjointAt (db : List NeonRow) (branchId subjectKey validAt txAt : Nat) : Prop :=
  match db with
  | [] => True
  | r :: rs =>
    (visible2D r branchId subjectKey validAt txAt = true →
      ∀ s, s ∈ rs → visible2D s branchId subjectKey validAt txAt = false) ∧
    PairwiseDisjointAt rs branchId subjectKey validAt txAt

private theorem queryAsOf_nil_of_all_false
    (db : List NeonRow) (branchId subjectKey validAt txAt : Nat)
    (hAll : ∀ s, s ∈ db → visible2D s branchId subjectKey validAt txAt = false) :
    queryAsOf db branchId subjectKey validAt txAt = [] := by
  induction db with
  | nil => rfl
  | cons r rs ih =>
    have hr : visible2D r branchId subjectKey validAt txAt = false := hAll r (by simp)
    have hrs : ∀ s, s ∈ rs → visible2D s branchId subjectKey validAt txAt = false :=
      fun s hs => hAll s (by simp [hs])
    simp [queryAsOf, hr, ih hrs]

/-- Theorem 6: Under the GiST active non-overlapping invariant, `queryAsOf` returns at most 1 row. -/
theorem asOf_unique_of_pairwise_disjoint
    (db : List NeonRow) (branchId subjectKey validAt txAt : Nat)
    (hDisj : PairwiseDisjointAt db branchId subjectKey validAt txAt) :
    (queryAsOf db branchId subjectKey validAt txAt).length ≤ 1 := by
  induction db with
  | nil => simp [queryAsOf]
  | cons r rs ih =>
    rcases hDisj with ⟨hHead, hTail⟩
    cases hVis : visible2D r branchId subjectKey validAt txAt
    · simp [queryAsOf, hVis]
      exact ih hTail
    · have hEmpty : queryAsOf rs branchId subjectKey validAt txAt = [] :=
        queryAsOf_nil_of_all_false rs branchId subjectKey validAt txAt (hHead hVis)
      simp [queryAsOf, hVis, hEmpty]

/-- Theorem 7: Any record committed strictly after `txAt` has `visible2D = false` (zero future leakage). -/
theorem zero_future_tx_leakage
    (r : NeonRow) (branchId subjectKey validAt txAt : Nat)
    (hFuture : txAt < r.txFrom) :
    visible2D r branchId subjectKey validAt txAt = false := by
  unfold visible2D visibleTx inHalfOpen
  have hNotLe : ¬ (r.txFrom ≤ txAt) := Nat.not_le_of_gt hFuture
  simp [hNotLe]

/-- Theorem 8: Appending a future-committed record (`txAt < r.txFrom`) leaves `queryAsOf` unchanged. -/
theorem append_future_tx_preserves_asOf
    (db : List NeonRow) (r : NeonRow) (branchId subjectKey validAt txAt : Nat)
    (hFuture : txAt < r.txFrom) :
    queryAsOf (db ++ [r]) branchId subjectKey validAt txAt =
      queryAsOf db branchId subjectKey validAt txAt := by
  induction db with
  | nil =>
    have hF : visible2D r branchId subjectKey validAt txAt = false :=
      zero_future_tx_leakage r branchId subjectKey validAt txAt hFuture
    simp [queryAsOf, hF]
  | cons x xs ih =>
    by_cases hVis : visible2D x branchId subjectKey validAt txAt = true
    · simp [queryAsOf, hVis, ih]
    · have hFalse : visible2D x branchId subjectKey validAt txAt = false :=
        Bool.eq_false_iff.mpr hVis
      simp [queryAsOf, hFalse, ih]

/-- Close an active row matching `(branchId, subjectKey)` at `txClose`. -/
def closeRowAt (r : NeonRow) (branchId subjectKey txClose : Nat) : NeonRow :=
  if decide (r.branchId = branchId) && decide (r.subjectKey = subjectKey) && r.txUntil.isNone then
    { r with txUntil := some txClose }
  else
    r

def closeBranchSubjectAt (db : List NeonRow) (branchId subjectKey txClose : Nat) : List NeonRow :=
  db.map (fun r => closeRowAt r branchId subjectKey txClose)

/-- Theorem 9: Closing active rows at `txClose > txAt` leaves `queryAsOf ... txAt` invariant. -/
theorem close_future_tx_preserves_asOf
    (db : List NeonRow) (targetBranch targetSubj branchId subjectKey validAt txAt txClose : Nat)
    (hFuture : txAt < txClose) :
    queryAsOf (closeBranchSubjectAt db targetBranch targetSubj txClose) branchId subjectKey validAt txAt =
      queryAsOf db branchId subjectKey validAt txAt := by
  induction db with
  | nil => rfl
  | cons r rs ih =>
    unfold closeBranchSubjectAt at ih ⊢
    simp only [List.map_cons, queryAsOf]
    by_cases hMatch :
        (decide (r.branchId = targetBranch) && decide (r.subjectKey = targetSubj) && r.txUntil.isNone) = true
    · have hClose : closeRowAt r targetBranch targetSubj txClose = { r with txUntil := some txClose } := by
        simp [closeRowAt, hMatch]
      have hNone : r.txUntil = none := by
        simp only [Bool.and_eq_true, Option.isNone_iff_eq_none] at hMatch
        exact hMatch.2
      have hFact : toSnapshotFact { r with txUntil := some txClose } = toSnapshotFact r := by
        simp [toSnapshotFact]
      have hVisEq :
          visible2D { r with txUntil := some txClose } branchId subjectKey validAt txAt =
            visible2D r branchId subjectKey validAt txAt := by
        unfold visible2D visibleTx inHalfOpen
        simp [hNone, hFuture]
      rw [hClose, hVisEq, hFact]
      cases visible2D r branchId subjectKey validAt txAt <;> simp [ih]
    · have hNoClose : closeRowAt r targetBranch targetSubj txClose = r := by
        simp [closeRowAt, hMatch]
      rw [hNoClose]
      cases visible2D r branchId subjectKey validAt txAt <;> simp [ih]

/-! ## Section 3: Neon Copy-on-Write Branch Forking & Isolation -/

def cloneRowForFork (childBranch asOfTx : Nat) (r : NeonRow) : NeonRow :=
  let closedAtFork :=
    match r.txUntil with
    | none    => none
    | some tu => if tu ≤ asOfTx then some tu else none
  { r with branchId := childBranch, txUntil := closedAtFork }

def forkRows (db : List NeonRow) (parentBranch childBranch asOfTx : Nat) : List NeonRow :=
  (db.filter (fun r => decide (r.branchId = parentBranch) && decide (r.txFrom ≤ asOfTx))).map
    (cloneRowForFork childBranch asOfTx)

def forkBranch (db : List NeonRow) (parentBranch childBranch asOfTx : Nat) : List NeonRow :=
  db ++ forkRows db parentBranch childBranch asOfTx

private theorem queryAsOf_append (xs ys : List NeonRow) (b s v t : Nat) :
    queryAsOf (xs ++ ys) b s v t = queryAsOf xs b s v t ++ queryAsOf ys b s v t := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.cons_append, queryAsOf]
    cases visible2D x b s v t <;> simp [ih]

private theorem visible2D_wrong_branch (r : NeonRow) (b s v t : Nat) (hNe : r.branchId ≠ b) :
    visible2D r b s v t = false := by
  unfold visible2D
  simp [hNe]

private theorem queryAsOf_nil_of_branch_disjoint
    (xs : List NeonRow) (b s v t : Nat)
    (hNe : ∀ r, r ∈ xs → r.branchId ≠ b) :
    queryAsOf xs b s v t = [] := by
  apply queryAsOf_nil_of_all_false
  intro r hr
  exact visible2D_wrong_branch r b s v t (hNe r hr)

/-- Theorem 10: Forking `childBranch` from `parentBranch` leaves all `parentBranch` queries unchanged. -/
theorem fork_preserves_parent_queries
    (db : List NeonRow) (parentBranch childBranch asOfTx subjectKey validAt txAt : Nat)
    (hNe : childBranch ≠ parentBranch) :
    queryAsOf (forkBranch db parentBranch childBranch asOfTx) parentBranch subjectKey validAt txAt =
      queryAsOf db parentBranch subjectKey validAt txAt := by
  unfold forkBranch
  rw [queryAsOf_append]
  have hEmpty : queryAsOf (forkRows db parentBranch childBranch asOfTx) parentBranch subjectKey validAt txAt = [] := by
    apply queryAsOf_nil_of_branch_disjoint
    intro r hr
    unfold forkRows at hr
    simp only [List.mem_map] at hr
    rcases hr with ⟨src, _, rfl⟩
    simp [cloneRowForFork, hNe]
  rw [hEmpty, List.append_nil]

private theorem visibleTx_clone_eq_of_le
    (r : NeonRow) (childBranch asOfTx txAt : Nat) (hTxLe : txAt ≤ asOfTx) :
    visibleTx (cloneRowForFork childBranch asOfTx r) txAt = visibleTx r txAt := by
  unfold visibleTx cloneRowForFork inHalfOpen
  cases hTu : r.txUntil with
  | none => simp
  | some tu =>
    by_cases hTuLe : tu ≤ asOfTx
    · simp [hTuLe]
    · have hLt : txAt < tu := Nat.lt_of_le_of_lt hTxLe (Nat.gt_of_not_le hTuLe)
      simp [hTuLe, hLt]

private theorem queryAsOf_forkRows_eq
    (db : List NeonRow) (parentBranch childBranch asOfTx subjectKey validAt txAt : Nat)
    (hTxLe : txAt ≤ asOfTx) :
    queryAsOf (forkRows db parentBranch childBranch asOfTx) childBranch subjectKey validAt txAt =
      (queryAsOf db parentBranch subjectKey validAt txAt).map
        (fun f => { f with branchId := childBranch }) := by
  induction db with
  | nil => rfl
  | cons r rs ih =>
    unfold forkRows at ih ⊢
    simp only [List.filter_cons]
    by_cases hFilt : (decide (r.branchId = parentBranch) && decide (r.txFrom ≤ asOfTx)) = true
    · simp only [hFilt, ↓reduceIte, List.map_cons, queryAsOf]
      have hCloneVis :
          visible2D (cloneRowForFork childBranch asOfTx r) childBranch subjectKey validAt txAt =
            visible2D r parentBranch subjectKey validAt txAt := by
        have hBranch : r.branchId = parentBranch := by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at hFilt
          exact hFilt.1
        unfold visible2D
        rw [visibleTx_clone_eq_of_le r childBranch asOfTx txAt hTxLe]
        simp [cloneRowForFork, hBranch]
        try rfl
      have hFactMap :
          toSnapshotFact (cloneRowForFork childBranch asOfTx r) =
            { toSnapshotFact r with branchId := childBranch } := by
        simp [toSnapshotFact, cloneRowForFork]
      rw [hCloneVis]
      cases hVis : visible2D r parentBranch subjectKey validAt txAt <;> simp [hFactMap, ih]
    · simp only [hFilt]
      have hVisFalse : visible2D r parentBranch subjectKey validAt txAt = false := by
        by_cases hB : r.branchId = parentBranch
        · have hNotLe : ¬ (r.txFrom ≤ asOfTx) := by
            intro hLe
            have : (decide (r.branchId = parentBranch) && decide (r.txFrom ≤ asOfTx)) = true := by
              simp [hB, hLe]
            exact hFilt this
          have hGt : txAt < r.txFrom := Nat.lt_of_le_of_lt hTxLe (Nat.gt_of_not_le hNotLe)
          exact zero_future_tx_leakage r parentBranch subjectKey validAt txAt hGt
        · exact visible2D_wrong_branch r parentBranch subjectKey validAt txAt hB
      simp only [queryAsOf, hVisFalse]
      exact ih

/-- Theorem 11: Copy-on-write snapshot parity at `txAt <= asOfTx` on a fresh `childBranch`. -/
theorem fork_child_snapshot_parity
    (db : List NeonRow) (parentBranch childBranch asOfTx subjectKey validAt txAt : Nat)
    (hFresh : ∀ r, r ∈ db → r.branchId ≠ childBranch)
    (hTxLe : txAt ≤ asOfTx) :
    queryAsOf (forkBranch db parentBranch childBranch asOfTx) childBranch subjectKey validAt txAt =
      (queryAsOf db parentBranch subjectKey validAt txAt).map
        (fun f => { f with branchId := childBranch }) := by
  unfold forkBranch
  rw [queryAsOf_append]
  have hEmpty : queryAsOf db childBranch subjectKey validAt txAt = [] :=
    queryAsOf_nil_of_branch_disjoint db childBranch subjectKey validAt txAt hFresh
  rw [hEmpty, List.nil_append]
  exact queryAsOf_forkRows_eq db parentBranch childBranch asOfTx subjectKey validAt txAt hTxLe

/-- Theorem 12 (`fork_isolation` — child write non-interference):
    Appending any record on `childBranch` never modifies `parentBranch` queries. -/
theorem child_append_noninterference_parent
    (db : List NeonRow) (r : NeonRow) (parentBranch subjectKey validAt txAt : Nat)
    (hNe : r.branchId ≠ parentBranch) :
    queryAsOf (db ++ [r]) parentBranch subjectKey validAt txAt =
      queryAsOf db parentBranch subjectKey validAt txAt := by
  rw [queryAsOf_append]
  have hEmpty : queryAsOf [r] parentBranch subjectKey validAt txAt = [] :=
    queryAsOf_nil_of_branch_disjoint [r] parentBranch subjectKey validAt txAt (by
      intro x hx
      simp only [List.mem_singleton] at hx
      subst hx
      exact hNe)
  rw [hEmpty, List.append_nil]

/-- Theorem 13 (`fork_isolation` — child closure non-interference):
    Closing active intervals on `childBranch` never modifies `parentBranch` queries. -/
theorem child_close_noninterference_parent
    (db : List NeonRow) (childBranch parentBranch targetSubj txClose subjectKey validAt txAt : Nat)
    (hNe : childBranch ≠ parentBranch) :
    queryAsOf (closeBranchSubjectAt db childBranch targetSubj txClose) parentBranch subjectKey validAt txAt =
      queryAsOf db parentBranch subjectKey validAt txAt := by
  induction db with
  | nil => rfl
  | cons r rs ih =>
    unfold closeBranchSubjectAt at ih ⊢
    simp only [List.map_cons, queryAsOf]
    by_cases hR : r.branchId = parentBranch
    · have hNoMatch :
          (decide (r.branchId = childBranch) && decide (r.subjectKey = targetSubj) && r.txUntil.isNone) = false := by
        have hNotChild : r.branchId ≠ childBranch := fun hc => hNe (hc.symm.trans hR)
        simp [hNotChild]
      have hSame : closeRowAt r childBranch targetSubj txClose = r := by
        simp [closeRowAt, hNoMatch]
      rw [hSame]
      cases visible2D r parentBranch subjectKey validAt txAt <;> simp [ih]
    · have hCloseBranch : (closeRowAt r childBranch targetSubj txClose).branchId = r.branchId := by
        unfold closeRowAt
        split <;> rfl
      have hV1 : visible2D r parentBranch subjectKey validAt txAt = false :=
        visible2D_wrong_branch r parentBranch subjectKey validAt txAt hR
      have hV2 : visible2D (closeRowAt r childBranch targetSubj txClose) parentBranch subjectKey validAt txAt = false :=
        visible2D_wrong_branch _ parentBranch subjectKey validAt txAt (by rw [hCloseBranch]; exact hR)
      simp [hV1, hV2, ih]

/-- Theorem 14: Parent-branch writes never leak into an isolated `childBranch`. -/
theorem parent_write_noninterference_child
    (db : List NeonRow) (r : NeonRow) (childBranch subjectKey validAt txAt : Nat)
    (hParent : r.branchId ≠ childBranch) :
    queryAsOf (db ++ [r]) childBranch subjectKey validAt txAt =
      queryAsOf db childBranch subjectKey validAt txAt :=
  child_append_noninterference_parent db r childBranch subjectKey validAt txAt hParent

/-! ## Section 4: Partial HNSW Index Predicate, PgBouncer Idempotency & Security Lattice -/

/-- SQL partial index predicate `WHERE tx_until IS NULL`. -/
def inPartialHnswIndex (r : NeonRow) : Bool :=
  r.txUntil.isNone

/-- Theorem 15: Partial HNSW index `WHERE tx_until IS NULL` is exact at any live frontier `txNow`
    where all commits and closures have timestamp `<= txNow`. -/
theorem partial_hnsw_index_sound_for_live
    (r : NeonRow) (txNow : Nat)
    (hCommitted : r.txFrom ≤ txNow)
    (hClosedAtOrBefore : ∀ tu : Nat, r.txUntil = some tu → tu ≤ txNow) :
    inPartialHnswIndex r = true ↔ visibleTx r txNow = true := by
  unfold inPartialHnswIndex visibleTx inHalfOpen
  cases hTu : r.txUntil with
  | none =>
    simp [hCommitted]
  | some tu =>
    have hLe : tu ≤ txNow := hClosedAtOrBefore tu hTu
    have hNotLt : ¬ (txNow < tu) := Nat.not_lt_of_ge hLe
    simp [hNotLt]

/-- Theorem 16: Every closed tombstone (`txUntil = some tu`) is excluded from the partial HNSW index. -/
theorem partial_hnsw_excludes_tombstones
    (r : NeonRow) (tu : Nat) (hClosed : r.txUntil = some tu) :
    inPartialHnswIndex r = false := by
  simp [inPartialHnswIndex, hClosed]

/-- Stateless idempotent append (`INSERT ... ON CONFLICT (branch_id, episode_id) DO NOTHING`),
    ensuring safe automatic retries under PgBouncer transaction pooling (`prepare_threshold = None`). -/
def upsertIdempotent (db : List NeonRow) (r : NeonRow) : List NeonRow :=
  if db.any (fun x => decide (x.branchId = r.branchId) && decide (x.episodeId = r.episodeId)) then
    db
  else
    db ++ [r]

private theorem any_upsert_key_true (db : List NeonRow) (r : NeonRow) :
    (upsertIdempotent db r).any
      (fun x => decide (x.branchId = r.branchId) && decide (x.episodeId = r.episodeId)) = true := by
  unfold upsertIdempotent
  by_cases hHas : db.any (fun x => decide (x.branchId = r.branchId) && decide (x.episodeId = r.episodeId)) = true
  · simp [hHas]
  · have hFalse :
        db.any (fun x => decide (x.branchId = r.branchId) && decide (x.episodeId = r.episodeId)) = false :=
      Bool.eq_false_iff.mpr hHas
    simp [hFalse, List.any_append]

/-- Theorem 17: PgBouncer transaction-mode stateless retry idempotency. -/
theorem pgbouncer_stateless_upsert_idempotent (db : List NeonRow) (r : NeonRow) :
    upsertIdempotent (upsertIdempotent db r) r = upsertIdempotent db r := by
  have hPresent := any_upsert_key_true db r
  calc
    upsertIdempotent (upsertIdempotent db r) r
        = if (upsertIdempotent db r).any
              (fun x => decide (x.branchId = r.branchId) && decide (x.episodeId = r.episodeId))
          then upsertIdempotent db r
          else upsertIdempotent db r ++ [r] := rfl
    _   = upsertIdempotent db r := by simp [hPresent]

/-- Security & integrity lattice clearance predicate (`secrecyMask <= maxSecrecy` and `minIntegrity <= integrityLevel`). -/
def latticeAdmitted (r : NeonRow) (maxSecrecy minIntegrity : Nat) : Bool :=
  decide (r.secrecyMask ≤ maxSecrecy) && decide (minIntegrity ≤ r.integrityLevel)

/-- Theorem 18: Secrecy and integrity lattice filtering is monotone under clearance tightening. -/
theorem secrecy_integrity_lattice_monotone
    (r : NeonRow) (maxSecTight maxSecLoose minIntTight minIntLoose : Nat)
    (hSec : maxSecTight ≤ maxSecLoose)
    (hInt : minIntLoose ≤ minIntTight)
    (hAdm : latticeAdmitted r maxSecTight minIntTight = true) :
    latticeAdmitted r maxSecLoose minIntLoose = true := by
  unfold latticeAdmitted at hAdm ⊢
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hAdm ⊢
  exact ⟨Nat.le_trans hAdm.1 hSec, Nat.le_trans hInt hAdm.2⟩

end TemporalGabaMemory.NeonBitemporal
