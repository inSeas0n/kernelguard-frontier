-- Negative Control 1 (MUST FAIL elaboration rc=1):
-- Stale parity reuse falsely claims matching 1-bit parity (0 % 2 = 2 % 2) implies occ_p = occ_c.
import OccursPhaseAndMBarrier

open KernelGuard.T1

theorem neg_stale_parity_claims_sync :
    phaseParity 0 = phaseParity 2 → (0 : Nat) = 2 := by
  intro _
  decide
