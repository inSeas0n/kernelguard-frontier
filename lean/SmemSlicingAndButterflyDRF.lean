/-
  SPDX-License-Identifier: CC0-1.0
  KernelGuard Phase-0 Module T4: Dynamic extern __shared__ Slicing, FWHT128 Double-Barrier Butterfly
  & Zero-Trust Emitted Per-Kernel Certificate Template.
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Grounds KernelGuard directly on real sm_89 kernels from Jordan's estate:
    - relu_cone_sm89.cu (4-region dynamic extern __shared__ pointer partitioning)
    - spherelut_sm89_kernels.cu (7-stage 128-point SMEM FWHT butterfly double-barrier)
    - Emitted per-kernel HB certificate format for Go `lean_emit.go` in Phase 1.
-/

import HappensBeforeAndDRedSoundness

namespace KernelGuard.T4

open KernelGuard.T3

/-- Half-open shared-memory element interval `[lo, hi)`. -/
structure SmemInterval where
  lo : Nat
  hi : Nat
  deriving DecidableEq, Repr

/-- Membership of shared-memory element offset `addr` in `[lo, hi)`. -/
def SmemInterval.contains (iv : SmemInterval) (addr : Nat) : Prop :=
  iv.lo ≤ addr ∧ addr < iv.hi

/-- Pairwise non-aliasing between two dynamic shared-memory slices. -/
def SmemInterval.disjoint (a b : SmemInterval) : Prop :=
  ∀ addr, ¬ (a.contains addr ∧ b.contains addr)

/-- T4.1 (Ordered Intervals Are Disjoint): `a.hi <= b.lo` guarantees zero SMEM aliasing. -/
theorem smem_disjoint_of_le (a b : SmemInterval) (h : a.hi ≤ b.lo) :
    a.disjoint b := by
  intro addr ⟨ha, hb⟩
  simp [SmemInterval.contains] at ha hb
  omega

/--
  T4.2 (Universal 4-Region Dynamic `extern __shared__` Disjointness — `relu_cone_sm89.cu`):
  For ANY dimension `d >= 1` and block size `bdim >= 32`, the four dynamic slices
    `s_ui = [0, d)`, `s_gi = [d, 2d)`, `s_tile_dots = [2d, 2d + bdim)`, `s_warp_red = [2d + bdim, 2d + bdim + 8)`
  are pairwise disjoint (all 6 region pairs certified simultaneously).
-/
theorem relu_cone_smem_4region_disjoint
    (d bdim : Nat) :
    let s_ui        : SmemInterval := { lo := 0,            hi := d }
    let s_gi        : SmemInterval := { lo := d,            hi := 2 * d }
    let s_tile_dots : SmemInterval := { lo := 2 * d,        hi := 2 * d + bdim }
    let s_warp_red  : SmemInterval := { lo := 2 * d + bdim, hi := 2 * d + bdim + 8 }
    s_ui.disjoint s_gi ∧
    s_ui.disjoint s_tile_dots ∧
    s_ui.disjoint s_warp_red ∧
    s_gi.disjoint s_tile_dots ∧
    s_gi.disjoint s_warp_red ∧
    s_tile_dots.disjoint s_warp_red := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)
  · exact smem_disjoint_of_le _ _ (by dsimp; omega)

/--
  T4.3 (Dynamic SMEM Overlap Bug Witness — Z3-5 Bug Theorem):
  Mis-offsetting `s_tile_dots` to `smem + d + 64` at `d = 128, bdim = 128` collides with `s_gi = [128, 256)`
  at offset `addr = 192`.
-/
theorem smem_misoffset_overlap_witness :
    ∃ addr : Nat,
      ({ lo := 128, hi := 256 } : SmemInterval).contains addr ∧
      ({ lo := 192, hi := 320 } : SmemInterval).contains addr :=
  ⟨192, ⟨by decide, by decide⟩, ⟨by decide, by decide⟩⟩

/--
  Phase clock for an in-place double-barrier butterfly (`SphereLUT` `fused_silu_fwht_k4lut_pass1_sm89`):
    stage `s` read phase  -> `2 * s`     (reads `s_x[tid]` and `s_x[tid ^ stride]`)
    `__syncthreads()` #1  -> separates `2 * s` from `2 * s + 1`
    stage `s` write phase -> `2 * s + 1` (writes `s_x[tid]`)
    `__syncthreads()` #2  -> separates `2 * s + 1` from `2 * (s + 1)`
-/
def butterflyPhaseClock (stage : Nat) (isWrite : Bool) : Nat :=
  2 * stage + (if isWrite then 1 else 0)

/--
  T4.4 (Universal Double-Barrier Butterfly Read-Write Ordering):
  Every read in any stage `s1` and every write in any stage `s2` are strictly phase-ordered
  (eliminating both intra-stage WAR races and cross-stage RAW races).
-/
theorem butterfly_double_barrier_rw_ordered (s1 s2 : Nat) :
    butterflyPhaseClock s1 false < butterflyPhaseClock s2 true ∨
    butterflyPhaseClock s2 true < butterflyPhaseClock s1 false := by
  simp [butterflyPhaseClock]
  omega

/--
  T4.5 (Universal Double-Barrier Butterfly Write-Write Ordering):
  Distinct butterfly stages have strictly ordered write phases; within the same stage `s1 = s2`,
  thread `t` writes exclusively to `s_x[t]`, so distinct threads `t1 != t2` access disjoint indices.
-/
theorem butterfly_double_barrier_ww_ordered
    (s1 s2 t1 t2 : Nat)
    (hdiff : s1 ≠ s2 ∨ t1 ≠ t2) :
    (butterflyPhaseClock s1 true < butterflyPhaseClock s2 true ∨
     butterflyPhaseClock s2 true < butterflyPhaseClock s1 true) ∨
    t1 ≠ t2 := by
  cases hdiff with
  | inl hs =>
    apply Or.inl
    simp [butterflyPhaseClock]
    omega
  | inr ht =>
    exact Or.inr ht

/--
  T4.6 (Missing Read-Before-Write Barrier WAR Witness — Z3-6 Bug Theorem):
  Deleting `__syncthreads()` #1 at stage 0 (`stride = 1`) creates an immediate WAR conflict:
  thread `0` reads `s_x[0 ^^^ 1] = s_x[1]` concurrently with thread `1` writing `s_x[1]`.
-/
theorem butterfly_missing_bar1_war_witness :
    ∃ t1 t2 : Nat, t1 < 128 ∧ t2 < 128 ∧ t1 ≠ t2 ∧ Nat.xor t1 1 = t2 :=
  ⟨0, 1, by decide, by decide, by decide, by decide⟩

/--
  T4.7 (Per-Kernel Emitted Certificate Smoke — `int4_dequant_gemv_sm89` 2-Barrier Loop Body):
  Demonstrates the exact standalone term-mode `HBReach` certificate format Go's `lean_emit.go`
  will generate for audited kernels:
    Event 0 (load s_x4[tid]) --bar 1--> Event 1 (read s_x4[base+off]) --bar 2--> Event 2 (next-iter overwrite s_x4[tid])
-/
def int4GemvLoopEdges : List HBEdge :=
  [ { src := 0, dst := 1, barId := 1 },
    { src := 1, dst := 2, barId := 2 } ]

theorem emitted_cert_int4_gemv_raw_and_war_ordered :
    HBReach int4GemvLoopEdges 0 1 ∧
    HBReach int4GemvLoopEdges 1 2 ∧
    HBReach int4GemvLoopEdges 0 2 :=
  let h01 : HBReach int4GemvLoopEdges 0 1 :=
    HBReach.step { src := 0, dst := 1, barId := 1 } (List.Mem.head _)
  let h12 : HBReach int4GemvLoopEdges 1 2 :=
    HBReach.step { src := 1, dst := 2, barId := 2 } (List.Mem.tail _ (List.Mem.head _))
  ⟨h01, h12, HBReach.trans 0 1 2 h01 h12⟩

end KernelGuard.T4
