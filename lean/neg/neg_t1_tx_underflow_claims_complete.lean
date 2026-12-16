-- Negative Control 2 (MUST FAIL elaboration rc=1):
-- Async transaction byte underflow (128 < 256) falsely claims mbarrier phase completion.
import OccursPhaseAndMBarrier

open KernelGuard.T1

theorem neg_tx_underflow_claims_complete :
    ({ expectedArrivals := 1, arrivals := 1, expectedTx := 256, txBytes := 128, completedOcc := 0 } : MBarrierState).phaseComplete := by
  simp [MBarrierState.phaseComplete]
