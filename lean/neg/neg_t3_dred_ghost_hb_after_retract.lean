-- Negative Control 7 (MUST FAIL elaboration rc=1):
-- Ghost happens-before edge falsely claims HBReach survives after DRed-HB retracts barrier 1.
import HappensBeforeAndDRedSoundness

open KernelGuard.T3

theorem neg_dred_ghost_hb_after_retract :
    HBReach (retractBarrier [{ src := 0, dst := 1, barId := 1 }] 1) 0 1 := by
  exact HBReach.step { src := 0, dst := 1, barId := 1 } (by simp [retractBarrier])
