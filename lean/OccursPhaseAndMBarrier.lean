/-
  SPDX-License-Identifier: CC0-1.0
  KernelGuard Phase-0 Module T1: Static Occurrence-Count Abstraction & PTX mbarrier Semantics
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Formalizes the TensorRace / SentryWard occurrence-count reduction:
  Under uniform participation, tx-byte balance, and bounded producer-consumer lead
  (occ_c <= occ_p <= occ_c + 1), the concrete 1-bit hardware mbarrier phase parity
  (occ % 2) faithfully tracks unbounded static occurrence equality (occ_p = occ_c),
  while stale parity reuse (forgetting to flip phase on wrap) admits a concrete premature-pass race.
-/

namespace KernelGuard.T1

/-- Hardware 1-bit mbarrier phase parity corresponding to static occurrence `occ`. -/
def phaseParity (occ : Nat) : Nat := occ % 2

/-- Concrete PTX mbarrier state in shared memory (arrivals, async tx-byte counter, completed occ). -/
structure MBarrierState where
  expectedArrivals : Nat
  arrivals         : Nat
  expectedTx       : Nat
  txBytes          : Nat
  completedOcc     : Nat
  deriving DecidableEq, Repr

/-- An mbarrier phase completes iff both thread arrivals and async transaction bytes match expectation. -/
def MBarrierState.phaseComplete (st : MBarrierState) : Prop :=
  st.arrivals = st.expectedArrivals ∧ st.txBytes = st.expectedTx

/-- Advance an mbarrier upon phase completion, resetting counters and incrementing `completedOcc`. -/
def MBarrierState.advancePhase (st : MBarrierState) : MBarrierState :=
  { expectedArrivals := st.expectedArrivals
    arrivals         := 0
    expectedTx       := st.expectedTx
    txBytes          := 0
    completedOcc     := st.completedOcc + 1 }

/--
  T1.1 (Universal Occurrence-Parity Lockstep Theorem):
  When producer occurrence `occ_p` never trails consumer `occ_c` and never laps it by more than 1
  (the circular-buffer lockstep invariant `occ_c <= occ_p <= occ_c + 1`),
  hardware 1-bit parity match `phaseParity occ_p = phaseParity occ_c` is necessary and sufficient
  for exact static occurrence match `occ_p = occ_c`.
-/
theorem occ_parity_lockstep
    (occ_p occ_c : Nat)
    (h_ge : occ_c ≤ occ_p)
    (h_le : occ_p ≤ occ_c + 1) :
    phaseParity occ_p = phaseParity occ_c ↔ occ_p = occ_c := by
  simp [phaseParity]
  omega

/-- T1.2: Advancing static occurrence by 1 always flips the 1-bit mbarrier phase parity. -/
theorem occ_step_flips_parity (occ : Nat) :
    phaseParity (occ + 1) ≠ phaseParity occ := by
  simp [phaseParity]
  omega

/-- T1.3: Advancing static occurrence by 2 aliases the 1-bit hardware phase parity. -/
theorem occ_two_steps_aliases_parity (occ : Nat) :
    phaseParity (occ + 2) = phaseParity occ := by
  simp [phaseParity]

/--
  T1.4 (Producer-Ahead Wait Soundness):
  If producer is exactly 1 occurrence ahead of consumer (`occ_p = occ_c + 1`),
  hardware parity wait strictly blocks (`phaseParity occ_p != phaseParity occ_c`).
-/
theorem mbarrier_producer_ahead_blocks
    (occ_p occ_c : Nat)
    (h_ahead : occ_p = occ_c + 1) :
    phaseParity occ_p ≠ phaseParity occ_c := by
  simp [phaseParity]
  omega

/--
  T1.5 (Stale-Parity Premature Pass Witness — Z3-1 Bug Theorem):
  Without the lockstep invariant (or when reusing phase 0 across wrap-around),
  a consumer at `occ_c = 2` observes matching parity `0 = 0` even while producer is still at `occ_p = 0`.
-/
theorem stale_parity_premature_pass_exists :
    ∃ occ_p occ_c : Nat, occ_p < occ_c ∧ phaseParity occ_p = phaseParity occ_c :=
  ⟨0, 2, by decide, by decide⟩

/-- T1.6 (Async Transaction Byte Underflow Blocks Completion): -/
theorem mbarrier_tx_underflow_blocks
    (st : MBarrierState)
    (h_short : st.txBytes < st.expectedTx) :
    ¬ st.phaseComplete := by
  intro h
  have htx := h.2
  omega

/-- T1.7 (Async Transaction Byte Overflow Violates Well-Formedness): -/
theorem mbarrier_tx_overflow_violates_balance
    (st : MBarrierState)
    (h_over : st.expectedTx < st.txBytes) :
    ¬ st.phaseComplete := by
  intro h
  have htx := h.2
  omega

/-- T1.8 (Arrival Deficit Blocks Completion): -/
theorem mbarrier_arrival_deficit_blocks
    (st : MBarrierState)
    (h_def : st.arrivals < st.expectedArrivals) :
    ¬ st.phaseComplete := by
  intro h
  have ha := h.1
  omega

/-- T1.9 (Phase Advance Flips Hardware Parity): -/
theorem mbarrier_advance_flips_parity (st : MBarrierState) :
    phaseParity st.advancePhase.completedOcc ≠ phaseParity st.completedOcc := by
  simp [MBarrierState.advancePhase, phaseParity]
  omega

end KernelGuard.T1
