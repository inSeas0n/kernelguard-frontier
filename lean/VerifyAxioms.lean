/-
  SPDX-License-Identifier: CC0-1.0
  KernelGuard Phase-0 Automated Axiom Audit Gate (32 Theorems across T1-T4).
  Verified under: lake env lean -D warningAsError=true -D warn.sorry=true VerifyAxioms.lean
-/

import OccursPhaseAndMBarrier
import CircularBufferAndCpAsync
import HappensBeforeAndDRedSoundness
import SmemSlicingAndButterflyDRF

-- T1: Static Occurrence-Count Abstraction & PTX mbarrier Semantics (9 theorems)
#print axioms KernelGuard.T1.occ_parity_lockstep
#print axioms KernelGuard.T1.occ_step_flips_parity
#print axioms KernelGuard.T1.occ_two_steps_aliases_parity
#print axioms KernelGuard.T1.mbarrier_producer_ahead_blocks
#print axioms KernelGuard.T1.stale_parity_premature_pass_exists
#print axioms KernelGuard.T1.mbarrier_tx_underflow_blocks
#print axioms KernelGuard.T1.mbarrier_tx_overflow_violates_balance
#print axioms KernelGuard.T1.mbarrier_arrival_deficit_blocks
#print axioms KernelGuard.T1.mbarrier_advance_flips_parity

-- T2: S-Stage Circular Ring Buffer, cp.async.wait_group N & Proxy Fence (7 theorems)
#print axioms KernelGuard.T2.circular_ring_drf
#print axioms KernelGuard.T2.circular_ring_off_by_one_race
#print axioms KernelGuard.T2.cp_async_wait_group_sound
#print axioms KernelGuard.T2.cp_async_wait_group_off_by_one_unsafe
#print axioms KernelGuard.T2.cp_async_wait_all_completes
#print axioms KernelGuard.T2.proxy_cross_boundary_iff_fence
#print axioms KernelGuard.T2.proxy_missing_fence_unordered

-- T3: Happens-Before DRF Transfer, Uniform-Barrier WF1 & DRed-HB Soundness (9 theorems)
#print axioms KernelGuard.T3.hb_reach_implies_sched_lt
#print axioms KernelGuard.T3.hb_ordered_implies_distinct_time
#print axioms KernelGuard.T3.hb_empty_false
#print axioms KernelGuard.T3.dred_retract_preserves_subset
#print axioms KernelGuard.T3.dred_retract_excludes_barrier
#print axioms KernelGuard.T3.dred_retract_no_ghost_hb
#print axioms KernelGuard.T3.divergent_barrier_refutes_wf1
#print axioms KernelGuard.T3.cta_uniform_guard_satisfies_wf1
#print axioms KernelGuard.T3.warp_early_return_divergent_deadlock

-- T4: Dynamic extern __shared__ Slicing, FWHT128 Double-Barrier & Emitted Cert Smoke (7 theorems)
#print axioms KernelGuard.T4.smem_disjoint_of_le
#print axioms KernelGuard.T4.relu_cone_smem_4region_disjoint
#print axioms KernelGuard.T4.smem_misoffset_overlap_witness
#print axioms KernelGuard.T4.butterfly_double_barrier_rw_ordered
#print axioms KernelGuard.T4.butterfly_double_barrier_ww_ordered
#print axioms KernelGuard.T4.butterfly_missing_bar1_war_witness
#print axioms KernelGuard.T4.emitted_cert_int4_gemv_raw_and_war_ordered
