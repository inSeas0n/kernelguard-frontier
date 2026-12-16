-- Negative Control 5 (MUST FAIL elaboration rc=1):
-- Missing fence.proxy.async falsely claims generic-to-async SMEM handoff is visible.
import CircularBufferAndCpAsync

open KernelGuard.T2

theorem neg_missing_proxy_fence :
    proxyVisible ProxyKind.generic ProxyKind.async false := by
  simp [proxyVisible]
