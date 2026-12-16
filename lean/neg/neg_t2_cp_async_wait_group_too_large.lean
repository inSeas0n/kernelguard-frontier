-- Negative Control 4 (MUST FAIL elaboration rc=1):
-- Off-by-one cp.async.wait_group (S - 1 = 2) falsely claims oldest stage 0 is complete in 3-stage pipeline.
import CircularBufferAndCpAsync

open KernelGuard.T2

theorem neg_cp_async_wait_group_too_large :
    cpAsyncGroupComplete 0 2 2 := by
  simp [cpAsyncGroupComplete]
  omega
