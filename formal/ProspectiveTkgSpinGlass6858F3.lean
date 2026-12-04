namespace ProspectiveTkgSpinGlass6858F3

/-!
  Prospective Bitemporal Spin-Glass TKG Consensus & Provenance Gate
  Package: HIBRIT-KESIF-202612041535-6858F3
  Sources:
    - arXiv:2511.06455v1 (Trajanoska, Stojanov & Trajanov, 2025)
    - Zenodo 23971186 (Sato, 2026, MRSI Collected Edition v1.4)
    - Zenodo 21214652 (Groff, 2026, Zero-Inference Prospective Commitment Term)
  Pure Init Lean 4 (--trust=0 -DwarningAsError=true), zero external axioms
  on all ledger/gate/frustration invariants, universally quantified constructive proofs.
-/

structure EdgeCandidate where
  edgeId : Nat
  observer : Nat
  subject : Nat
  target : Nat
  polarity : Bool
  validStart : Nat
  validEnd : Nat
  txStart : Nat
  txEnd : Nat
  originId : Nat
  revision : Nat
  prevChainHash : Nat
  sigValid : Bool
  commitmentOpen : Bool
  baseWeight : Nat
  prospectiveBoost : Nat
  deriving Repr, DecidableEq

inductive RejectReason where
  | unsignedEdge
  | invalidValidWindow
  | invalidTxWindow
  | nonMonotonicRevision
  | emptyOrigin
  | brokenHashChain
  deriving Repr, DecidableEq

inductive DecisionReceipt where
  | accepted (edgeId : Nat) (newHeadHash : Nat)
  | rejected (edgeId : Nat) (reason : RejectReason)
  deriving Repr, DecidableEq

structure RevEntry where
  observer : Nat
  subject : Nat
  target : Nat
  rev : Nat
  deriving Repr, DecidableEq

def matchKey (qObs qSub qTgt : Nat) (r : RevEntry) : Bool :=
  Nat.beq r.observer qObs && Nat.beq r.subject qSub && Nat.beq r.target qTgt

def lookupRev : List RevEntry -> Nat -> Nat -> Nat -> Nat
  | [], _, _, _ => 0
  | r :: rs, obs, sub, tgt =>
      if matchKey obs sub tgt r then r.rev else lookupRev rs obs sub tgt

def updateRev (entries : List RevEntry) (obs sub tgt newRev : Nat) : List RevEntry :=
  { observer := obs, subject := sub, target := tgt, rev := newRev } :: entries

def nextChainHash (prevHash : Nat) (e : EdgeCandidate) : Nat :=
  prevHash * 1315423911 + e.edgeId * 2654435761 + e.originId * 97531 + e.revision + 1

def effectiveWeight (e : EdgeCandidate) : Nat :=
  if e.commitmentOpen then e.baseWeight + e.prospectiveBoost else e.baseWeight

structure LedgerState where
  genesisHash : Nat
  headHash : Nat
  admittedRev : List EdgeCandidate
  revMap : List RevEntry
  deriving Repr

def emptyLedger (genesis : Nat) : LedgerState :=
  { genesisHash := genesis, headHash := genesis, admittedRev := [], revMap := [] }

def evalGate (st : LedgerState) (e : EdgeCandidate) : Except RejectReason EdgeCandidate :=
  if !e.sigValid then
    Except.error RejectReason.unsignedEdge
  else if !Nat.ble (e.validStart + 1) e.validEnd then
    Except.error RejectReason.invalidValidWindow
  else if !Nat.ble (e.txStart + 1) e.txEnd then
    Except.error RejectReason.invalidTxWindow
  else if !Nat.ble (lookupRev st.revMap e.observer e.subject e.target + 1) e.revision then
    Except.error RejectReason.nonMonotonicRevision
  else if !Nat.ble 1 e.originId then
    Except.error RejectReason.emptyOrigin
  else if !Nat.beq e.prevChainHash st.headHash then
    Except.error RejectReason.brokenHashChain
  else
    Except.ok e

def stepLedger (st : LedgerState) (e : EdgeCandidate) : LedgerState × DecisionReceipt :=
  match evalGate st e with
  | Except.error r => (st, DecisionReceipt.rejected e.edgeId r)
  | Except.ok eOk =>
      let h' := nextChainHash st.headHash eOk
      let st' : LedgerState := {
        genesisHash := st.genesisHash,
        headHash := h',
        admittedRev := eOk :: st.admittedRev,
        revMap := updateRev st.revMap eOk.observer eOk.subject eOk.target eOk.revision
      }
      (st', DecisionReceipt.accepted eOk.edgeId h')

def runLedger (st : LedgerState) : List EdgeCandidate -> LedgerState × List DecisionReceipt
  | [] => (st, [])
  | e :: es =>
      let (st1, rec1) := stepLedger st e
      let (st2, recs) := runLedger st1 es
      (st2, rec1 :: recs)

theorem unsigned_edge_rejected (st : LedgerState) (e : EdgeCandidate)
    (hUnsigned : e.sigValid = false) :
    evalGate st e = Except.error RejectReason.unsignedEdge := by
  unfold evalGate
  rw [hUnsigned]
  rfl

theorem step_unsigned_unchanged (st : LedgerState) (e : EdgeCandidate)
    (hUnsigned : e.sigValid = false) :
    stepLedger st e = (st, DecisionReceipt.rejected e.edgeId RejectReason.unsignedEdge) := by
  unfold stepLedger
  rw [unsigned_edge_rejected st e hUnsigned]

theorem evalGate_ok_properties (st : LedgerState) (e eOk : EdgeCandidate)
    (hOk : evalGate st e = Except.ok eOk) :
    eOk = e ∧
    e.sigValid = true ∧
    e.validStart < e.validEnd ∧
    e.txStart < e.txEnd ∧
    lookupRev st.revMap e.observer e.subject e.target < e.revision ∧
    1 ≤ e.originId ∧
    e.prevChainHash = st.headHash := by
  unfold evalGate at hOk
  cases hSig : e.sigValid with
  | false => rw [hSig] at hOk; contradiction
  | true =>
      rw [hSig] at hOk
      cases hVal : Nat.ble (e.validStart + 1) e.validEnd with
      | false => rw [hVal] at hOk; contradiction
      | true =>
          rw [hVal] at hOk
          cases hTx : Nat.ble (e.txStart + 1) e.txEnd with
          | false => rw [hTx] at hOk; contradiction
          | true =>
              rw [hTx] at hOk
              cases hRev : Nat.ble (lookupRev st.revMap e.observer e.subject e.target + 1) e.revision with
              | false => rw [hRev] at hOk; contradiction
              | true =>
                  rw [hRev] at hOk
                  cases hOrig : Nat.ble 1 e.originId with
                  | false => rw [hOrig] at hOk; contradiction
                  | true =>
                      rw [hOrig] at hOk
                      cases hHash : Nat.beq e.prevChainHash st.headHash with
                      | false => rw [hHash] at hOk; contradiction
                      | true =>
                          rw [hHash] at hOk
                          change Except.ok e = Except.ok eOk at hOk
                          injection hOk with hEq
                          exact ⟨hEq.symm, rfl, Nat.le_of_ble_eq_true hVal, Nat.le_of_ble_eq_true hTx, Nat.le_of_ble_eq_true hRev, Nat.le_of_ble_eq_true hOrig, Nat.eq_of_beq_eq_true hHash⟩

def AllSigned : List EdgeCandidate -> Prop
  | [] => True
  | e :: es => e.sigValid = true ∧ AllSigned es

theorem step_preserves_all_signed (st : LedgerState) (e : EdgeCandidate)
    (hInv : AllSigned st.admittedRev) :
    AllSigned (stepLedger st e).1.admittedRev := by
  unfold stepLedger
  cases hGate : evalGate st e with
  | error _ => exact hInv
  | ok eOk =>
      have hProps := evalGate_ok_properties st e eOk hGate
      rcases hProps with ⟨hEq, hSig, _, _, _, _, _⟩
      subst hEq
      exact ⟨hSig, hInv⟩

theorem runLedger_preserves_all_signed (ops : List EdgeCandidate) (st : LedgerState)
    (hInv : AllSigned st.admittedRev) :
    AllSigned (runLedger st ops).1.admittedRev := by
  induction ops generalizing st with
  | nil => exact hInv
  | cons e es ih =>
      unfold runLedger
      exact ih (stepLedger st e).1 (step_preserves_all_signed st e hInv)

theorem retroactive_revision_rejected (st : LedgerState) (e : EdgeCandidate)
    (hSig : e.sigValid = true)
    (hVal : Nat.ble (e.validStart + 1) e.validEnd = true)
    (hTx : Nat.ble (e.txStart + 1) e.txEnd = true)
    (hStale : Nat.ble (lookupRev st.revMap e.observer e.subject e.target + 1) e.revision = false) :
    evalGate st e = Except.error RejectReason.nonMonotonicRevision := by
  unfold evalGate
  rw [hSig, hVal, hTx, hStale]
  rfl

theorem inverted_valid_window_rejected (st : LedgerState) (e : EdgeCandidate)
    (hSig : e.sigValid = true)
    (hBadVal : Nat.ble (e.validStart + 1) e.validEnd = false) :
    evalGate st e = Except.error RejectReason.invalidValidWindow := by
  unfold evalGate
  rw [hSig, hBadVal]
  rfl

theorem other_observer_frame (entries : List RevEntry) (obs1 obs2 sub1 sub2 tgt1 tgt2 newRev : Nat)
    (hDiff : Nat.beq obs1 obs2 = false) :
    lookupRev (updateRev entries obs1 sub1 tgt1 newRev) obs2 sub2 tgt2 =
      lookupRev entries obs2 sub2 tgt2 := by
  change (if matchKey obs2 sub2 tgt2 { observer := obs1, subject := sub1, target := tgt1, rev := newRev } = true then newRev else lookupRev entries obs2 sub2 tgt2) = lookupRev entries obs2 sub2 tgt2
  unfold matchKey
  change (if (Nat.beq obs1 obs2 && Nat.beq sub1 sub2 && Nat.beq tgt1 tgt2) = true then newRev else lookupRev entries obs2 sub2 tgt2) = lookupRev entries obs2 sub2 tgt2
  rw [hDiff]
  rfl

theorem resolved_commitment_zero_boost (e : EdgeCandidate)
    (hResolved : e.commitmentOpen = false) :
    effectiveWeight e = e.baseWeight := by
  unfold effectiveWeight
  rw [hResolved]
  rfl

theorem prospective_salience_never_prunes (e : EdgeCandidate) :
    e.baseWeight ≤ effectiveWeight e := by
  unfold effectiveWeight
  cases e.commitmentOpen with
  | false => exact Nat.le_refl e.baseWeight
  | true => exact Nat.le_add_right e.baseWeight e.prospectiveBoost

inductive ValidProvenanceChain (genesis : Nat) : Nat -> List EdgeCandidate -> Prop where
  | nil : ValidProvenanceChain genesis genesis []
  | snoc {prevHead : Nat} {rest : List EdgeCandidate} (e : EdgeCandidate) :
      ValidProvenanceChain genesis prevHead rest ->
      e.sigValid = true ->
      e.validStart < e.validEnd ->
      e.txStart < e.txEnd ->
      1 ≤ e.originId ->
      e.prevChainHash = prevHead ->
      ValidProvenanceChain genesis (nextChainHash prevHead e) (e :: rest)

theorem broken_hash_chain_rejected (st : LedgerState) (e : EdgeCandidate)
    (hSig : e.sigValid = true)
    (hVal : Nat.ble (e.validStart + 1) e.validEnd = true)
    (hTx : Nat.ble (e.txStart + 1) e.txEnd = true)
    (hRev : Nat.ble (lookupRev st.revMap e.observer e.subject e.target + 1) e.revision = true)
    (hOrig : Nat.ble 1 e.originId = true)
    (hBroken : Nat.beq e.prevChainHash st.headHash = false) :
    evalGate st e = Except.error RejectReason.brokenHashChain := by
  unfold evalGate
  rw [hSig, hVal, hTx, hRev, hOrig, hBroken]
  rfl

theorem stepLedger_genesisHash (st : LedgerState) (e : EdgeCandidate) :
    (stepLedger st e).1.genesisHash = st.genesisHash := by
  unfold stepLedger
  cases evalGate st e <;> rfl

theorem runLedger_genesisHash (ops : List EdgeCandidate) (st : LedgerState) :
    (runLedger st ops).1.genesisHash = st.genesisHash := by
  induction ops generalizing st with
  | nil => rfl
  | cons e es ih =>
      unfold runLedger
      rw [ih (stepLedger st e).1, stepLedger_genesisHash st e]

theorem step_preserves_provenance_chain (st : LedgerState) (e : EdgeCandidate)
    (hChain : ValidProvenanceChain st.genesisHash st.headHash st.admittedRev) :
    ValidProvenanceChain (stepLedger st e).1.genesisHash
      (stepLedger st e).1.headHash (stepLedger st e).1.admittedRev := by
  unfold stepLedger
  cases hGate : evalGate st e with
  | error _ => exact hChain
  | ok eOk =>
      have hProps := evalGate_ok_properties st e eOk hGate
      rcases hProps with ⟨hEq, hSig, hVal, hTx, _, hOrig, hPrev⟩
      subst hEq
      exact ValidProvenanceChain.snoc eOk hChain hSig hVal hTx hOrig hPrev

theorem runLedger_preserves_provenance_chain (ops : List EdgeCandidate) (st : LedgerState)
    (hChain : ValidProvenanceChain st.genesisHash st.headHash st.admittedRev) :
    ValidProvenanceChain (runLedger st ops).1.genesisHash
      (runLedger st ops).1.headHash (runLedger st ops).1.admittedRev := by
  induction ops generalizing st with
  | nil => exact hChain
  | cons e es ih =>
      unfold runLedger
      exact ih (stepLedger st e).1 (step_preserves_provenance_chain st e hChain)

theorem runLedger_from_genesis_valid (genesis : Nat) (ops : List EdgeCandidate) :
    ValidProvenanceChain genesis
      (runLedger (emptyLedger genesis) ops).1.headHash
      (runLedger (emptyLedger genesis) ops).1.admittedRev := by
  have hChain := runLedger_preserves_provenance_chain ops (emptyLedger genesis) ValidProvenanceChain.nil
  have hGen : (runLedger (emptyLedger genesis) ops).1.genesisHash = genesis := runLedger_genesisHash ops (emptyLedger genesis)
  rw [hGen] at hChain
  exact hChain

theorem runLedger_receipt_completeness (ops : List EdgeCandidate) (st : LedgerState) :
    (runLedger st ops).2.length = ops.length := by
  induction ops generalizing st with
  | nil => rfl
  | cons e es ih =>
      unfold runLedger
      exact congrArg Nat.succ (ih (stepLedger st e).1)

theorem toulouse_triangle_frustration_no_zero_energy
    (su sv sw sigUV sigVW sigWU : Bool)
    (hFrust : bne (bne sigUV sigVW) sigWU = true) :
    ¬ (bne su sv = sigUV ∧ bne sv sw = sigVW ∧ bne sw su = sigWU) := by
  intro hSat
  rcases hSat with ⟨h1, h2, h3⟩
  rw [← h1, ← h2, ← h3] at hFrust
  cases su <;> cases sv <;> cases sw <;> contradiction

theorem two_mul_eq (m : Nat) : 2 * m = m + m := by
  calc 2 * m = (1 + 1) * m := rfl
    _ = 1 * m + 1 * m := Nat.add_mul 1 1 m
    _ = m + m := by rw [Nat.one_mul]

theorem sunflower_core_strictly_optimal (k m : Nat) (hLe : m ≤ k) :
    1 + (k - m) < m ↔ k + 2 ≤ 2 * m := by
  constructor
  · intro hLt
    have h1 : (1 + (k - m)) + m < m + m := Nat.add_lt_add_right hLt m
    have h2 : 1 + (k - m) + m = 1 + (k - m + m) := Nat.add_assoc 1 (k - m) m
    have h3 : k - m + m = k := Nat.sub_add_cancel hLe
    rw [h2, h3] at h1
    rw [Nat.add_comm 1 k, ← two_mul_eq m] at h1
    exact h1
  · intro hGe
    rw [two_mul_eq m] at hGe
    have h4 : k + 1 < m + m := hGe
    have h3 : k = k - m + m := (Nat.sub_add_cancel hLe).symm
    have hlhs : k + 1 = (1 + (k - m)) + m := by
      calc k + 1 = (k - m + m) + 1 := by rw [← h3]
        _ = 1 + (k - m + m) := Nat.add_comm (k - m + m) 1
        _ = (1 + (k - m)) + m := (Nat.add_assoc 1 (k - m) m).symm
    rw [hlhs] at h4
    exact Nat.lt_of_add_lt_add_right h4

theorem three_divides_pow_odd_plus_one : ∀ k : Nat, ∃ q : Nat, 2 ^ (2 * k + 1) + 1 = 3 * q
  | 0 => ⟨1, rfl⟩
  | k + 1 => by
      rcases three_divides_pow_odd_plus_one k with ⟨q, hq⟩
      refine ⟨2 ^ (2 * k + 1) + q, ?_⟩
      have hexp : 2 * (k + 1) + 1 = (2 * k + 1) + 2 := by
        calc 2 * (k + 1) + 1 = (2 * k + 2) + 1 := by rw [Nat.mul_succ]
          _ = 2 * k + (2 + 1) := Nat.add_assoc (2 * k) 2 1
          _ = 2 * k + (1 + 2) := rfl
          _ = (2 * k + 1) + 2 := (Nat.add_assoc (2 * k) 1 2).symm
      rw [hexp, Nat.pow_add]
      change 2 ^ (2 * k + 1) * 4 + 1 = 3 * (2 ^ (2 * k + 1) + q)
      have hm : 2 ^ (2 * k + 1) * 4 = 3 * 2 ^ (2 * k + 1) + 2 ^ (2 * k + 1) := by
        calc 2 ^ (2 * k + 1) * 4 = 2 ^ (2 * k + 1) * (3 + 1) := rfl
          _ = 2 ^ (2 * k + 1) * 3 + 2 ^ (2 * k + 1) * 1 := Nat.mul_add (2 ^ (2 * k + 1)) 3 1
          _ = 2 ^ (2 * k + 1) * 3 + 2 ^ (2 * k + 1) := by rw [Nat.mul_one]
          _ = 3 * 2 ^ (2 * k + 1) + 2 ^ (2 * k + 1) := by rw [Nat.mul_comm (2 ^ (2 * k + 1)) 3]
      rw [hm, Nat.add_assoc, hq, ← Nat.mul_add]

theorem wheel_even_numerator_divisible_by_six (k : Nat) :
    ∃ aEven : Nat, 2 * k * (2 ^ (2 * k + 1) + 1) = 6 * aEven := by
  rcases three_divides_pow_odd_plus_one k with ⟨q, hq⟩
  refine ⟨k * q, ?_⟩
  rw [hq]
  calc 2 * k * (3 * q) = 2 * (k * (3 * q)) := Nat.mul_assoc 2 k (3 * q)
    _ = 2 * ((k * 3) * q) := by rw [Nat.mul_assoc k 3 q]
    _ = 2 * ((3 * k) * q) := by rw [Nat.mul_comm k 3]
    _ = 2 * (3 * (k * q)) := by rw [Nat.mul_assoc 3 k q]
    _ = (2 * 3) * (k * q) := (Nat.mul_assoc 2 3 (k * q)).symm
    _ = 6 * (k * q) := rfl

theorem pow_even_mod_six_form : ∀ k : Nat, ∃ s : Nat, 2 ^ (2 * k + 2) = 6 * s + 4
  | 0 => ⟨0, rfl⟩
  | k + 1 => by
      rcases pow_even_mod_six_form k with ⟨s, hs⟩
      refine ⟨4 * s + 2, ?_⟩
      have hexp : 2 * (k + 1) + 2 = (2 * k + 2) + 2 := by rw [Nat.mul_succ]
      rw [hexp, Nat.pow_add, hs]
      change (6 * s + 4) * 4 = 6 * (4 * s + 2) + 4
      calc (6 * s + 4) * 4 = (6 * s) * 4 + 16 := Nat.add_mul (6 * s) 4 4
        _ = 6 * (s * 4) + (6 * 2 + 4) := by rw [Nat.mul_assoc 6 s 4]
        _ = 6 * (4 * s) + (6 * 2 + 4) := by rw [Nat.mul_comm s 4]
        _ = (6 * (4 * s) + 6 * 2) + 4 := (Nat.add_assoc (6 * (4 * s)) (6 * 2) 4).symm
        _ = 6 * (4 * s + 2) + 4 := by rw [← Nat.mul_add 6 (4 * s) 2]

theorem wheel_odd_numerator_divisible_by_six (k : Nat) :
    ∃ aOdd : Nat, (2 * k + 1) * (2 ^ (2 * k + 2) - 1) + 3 = 6 * aOdd := by
  rcases pow_even_mod_six_form k with ⟨s, hs⟩
  refine ⟨(2 * k + 1) * s + k + 1, ?_⟩
  rw [hs]
  have hsub : (6 * s + 4) - 1 = 6 * s + 3 := rfl
  rw [hsub]
  calc (2 * k + 1) * (6 * s + 3) + 3
      = (2 * k + 1) * (6 * s) + (2 * k + 1) * 3 + 3 := by rw [Nat.mul_add]
    _ = ((2 * k + 1) * 6) * s + (2 * k * 3 + 1 * 3) + 3 := by
        rw [Nat.mul_assoc (2 * k + 1) 6 s, Nat.add_mul (2 * k) 1 3]
    _ = (6 * (2 * k + 1)) * s + (2 * (k * 3) + 3) + 3 := by
        rw [Nat.mul_comm (2 * k + 1) 6, Nat.mul_assoc 2 k 3, Nat.one_mul]
    _ = 6 * ((2 * k + 1) * s) + (2 * (3 * k) + 3) + 3 := by
        rw [Nat.mul_assoc 6 (2 * k + 1) s, Nat.mul_comm k 3]
    _ = 6 * ((2 * k + 1) * s) + (6 * k + 3) + 3 := by
        rw [← Nat.mul_assoc 2 3 k]
    _ = 6 * ((2 * k + 1) * s) + (6 * k + 6) := by
        rw [Nat.add_assoc (6 * ((2 * k + 1) * s)) (6 * k + 3) 3, Nat.add_assoc (6 * k) 3 3]
    _ = 6 * ((2 * k + 1) * s) + (6 * k + 6 * 1) := rfl
    _ = (6 * ((2 * k + 1) * s) + 6 * k) + 6 * 1 := (Nat.add_assoc _ _ _).symm
    _ = 6 * ((2 * k + 1) * s + k) + 6 * 1 := by rw [← Nat.mul_add 6 ((2 * k + 1) * s) k]
    _ = 6 * ((2 * k + 1) * s + k + 1) := (Nat.mul_add 6 ((2 * k + 1) * s + k) 1).symm

#print axioms unsigned_edge_rejected
#print axioms runLedger_preserves_all_signed
#print axioms retroactive_revision_rejected
#print axioms other_observer_frame
#print axioms resolved_commitment_zero_boost
#print axioms runLedger_from_genesis_valid
#print axioms runLedger_receipt_completeness
#print axioms toulouse_triangle_frustration_no_zero_energy
#print axioms sunflower_core_strictly_optimal
#print axioms wheel_even_numerator_divisible_by_six
#print axioms wheel_odd_numerator_divisible_by_six

end ProspectiveTkgSpinGlass6858F3
