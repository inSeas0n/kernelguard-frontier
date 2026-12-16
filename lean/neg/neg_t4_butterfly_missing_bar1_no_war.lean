-- Negative Control 9 (MUST FAIL elaboration rc=1):
-- Deleting read-before-write butterfly barrier falsely claims no thread pair collides on (t1 ^^^ 1 = t2).
import SmemSlicingAndButterflyDRF

theorem neg_butterfly_missing_bar1_no_war :
    ∀ t1 t2 : Nat, t1 < 128 → t2 < 128 → t1 ≠ t2 → Nat.xor t1 1 ≠ t2 := by
  intro t1 t2 _ _ hne
  exact hne
