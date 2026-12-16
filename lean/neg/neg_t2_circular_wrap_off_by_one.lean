-- Negative Control 3 (MUST FAIL elaboration rc=1):
-- Off-by-one circular ring wrap (S = 3, empty_bar waits at k1 + 4) falsely claims (k1=0, k2=3) is ordered.
import CircularBufferAndCpAsync

open KernelGuard.T2

theorem neg_circular_wrap_off_by_one :
    ringProdBeforeCons 3 0 ∨ (0 + 3 + 1 ≤ 3) := by
  simp [ringProdBeforeCons]
  omega
