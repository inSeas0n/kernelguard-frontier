-- Negative Control 6 (MUST FAIL elaboration rc=1):
-- Warp-divergent early return (tid / 32 < 1) falsely claims uniform CTA barrier participation WF1.
import HappensBeforeAndDRedSoundness

open KernelGuard.T3

theorem neg_divergent_barrier_claims_wf1 :
    UniformBarrier 256 (fun tid => decide (tid / 32 < 1)) := by
  intro t1 t2 h1 h2
  omega
