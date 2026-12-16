-- Negative Control 8 (MUST FAIL elaboration rc=1):
-- Overlapping dynamic extern __shared__ slices [128, 256) and [192, 320) falsely claim disjointness.
import SmemSlicingAndButterflyDRF

open KernelGuard.T4

theorem neg_smem_overlap_claims_disjoint :
    ({ lo := 128, hi := 256 } : SmemInterval).disjoint ({ lo := 192, hi := 320 } : SmemInterval) := by
  exact smem_disjoint_of_le _ _ (by omega)
