import KernelGuard

/-!
# The Theorems of KernelGuard, Restated, and Their Axioms (`Challenge.lean`)

`lake build` builds this file. Structured after the Palomar / minimal-import `Challenge.lean`
convention (Pure `Init`-only Lean 4.37.0, `0` Mathlib):
- Each definitional `example` shows by `rfl` how every predicate, structure projection, and
  operator used by the main theorems unfolds into primitive Lean `Init` types (`Nat`, `Bool`,
  `List`, `Prop`).
- Each theorem `example` restates all 32 audited Phase-0 meta-theory theorems across the four
  core paper theorem families (`T1`–`T4`) with their full un-abbreviated types.
- Every `#guard_msgs` block fails the build unless every audited theorem matches its exact live
  axiom footprint strictly within `{propext, Classical.choice, Quot.sound}` (`11` zero-axiom,
  `4` `[propext]`-only, `1` `[propext, Quot.sound]`, `1` `[propext, Classical.choice]`,
  `15` `[propext, Classical.choice, Quot.sound]`; `0` `sorryAx`, `0` `Lean.ofReduceBool`,
  `0` `Lean.trustCompiler`, `0` custom axioms).
-/

open KernelGuard.T1
open KernelGuard.T2
open KernelGuard.T3
open KernelGuard.T4

namespace KernelGuard.Challenge

/-! ## Definitions (Definitional Unfolding Checks) -/

example (occ : Nat) : phaseParity occ = occ % 2 := rfl

example (st : MBarrierState) :
    st.phaseComplete = (st.arrivals = st.expectedArrivals ∧ st.txBytes = st.expectedTx) := rfl

example (st : MBarrierState) :
    st.advancePhase =
      { expectedArrivals := st.expectedArrivals
        arrivals         := 0
        expectedTx       := st.expectedTx
        txBytes          := 0
        completedOcc     := st.completedOcc + 1 } := rfl

example (S k : Nat) : slotOf S k = k % S := rfl

example (k_prod k_cons : Nat) : ringProdBeforeCons k_prod k_cons = (k_prod ≤ k_cons) := rfl

example (S k_cons k_prod : Nat) : ringConsBeforeProd S k_cons k_prod = (k_cons + S ≤ k_prod) := rfl

example (g g_committed waitN : Nat) :
    cpAsyncGroupComplete g g_committed waitN = (g + waitN < g_committed) := rfl

example (p1 p2 : ProxyKind) (hasProxyFence : Bool) :
    proxyVisible p1 p2 hasProxyFence = (p1 = p2 ∨ hasProxyFence = true) := rfl

example (edges : List HBEdge) (sched : Nat → Nat) :
    RespectsHB edges sched = (∀ e, e ∈ edges → sched e.src < sched e.dst) := rfl

example (edges : List HBEdge) (retractedBar : Nat) :
    retractBarrier edges retractedBar =
      edges.filter (fun e => decide (e.barId ≠ retractedBar)) := rfl

example (bdim : Nat) (pred : Nat → Bool) :
    UniformBarrier bdim pred = (∀ t1 t2, t1 < bdim → t2 < bdim → pred t1 = pred t2) := rfl

example (iv : SmemInterval) (addr : Nat) :
    iv.contains addr = (iv.lo ≤ addr ∧ addr < iv.hi) := rfl

example (a b : SmemInterval) :
    a.disjoint b = (∀ addr, ¬ (a.contains addr ∧ b.contains addr)) := rfl

example (stage : Nat) (isWrite : Bool) :
    butterflyPhaseClock stage isWrite = 2 * stage + (if isWrite then 1 else 0) := rfl

example :
    int4GemvLoopEdges =
      [ { src := 0, dst := 1, barId := 1 },
        { src := 1, dst := 2, barId := 2 } ] := rfl

/-! ## Theorem Family T1: Static Occurrence-Count Abstraction & PTX mbarrier Semantics -/

example (occ_p occ_c : Nat) (h_ge : occ_c ≤ occ_p) (h_le : occ_p ≤ occ_c + 1) :
    phaseParity occ_p = phaseParity occ_c ↔ occ_p = occ_c :=
  occ_parity_lockstep occ_p occ_c h_ge h_le

example (occ : Nat) :
    phaseParity (occ + 1) ≠ phaseParity occ :=
  occ_step_flips_parity occ

example (occ : Nat) :
    phaseParity (occ + 2) = phaseParity occ :=
  occ_two_steps_aliases_parity occ

example (occ_p occ_c : Nat) (h_ahead : occ_p = occ_c + 1) :
    phaseParity occ_p ≠ phaseParity occ_c :=
  mbarrier_producer_ahead_blocks occ_p occ_c h_ahead

example :
    ∃ occ_p occ_c : Nat, occ_p < occ_c ∧ phaseParity occ_p = phaseParity occ_c :=
  stale_parity_premature_pass_exists

example (st : MBarrierState) (h_short : st.txBytes < st.expectedTx) :
    ¬ st.phaseComplete :=
  mbarrier_tx_underflow_blocks st h_short

example (st : MBarrierState) (h_over : st.expectedTx < st.txBytes) :
    ¬ st.phaseComplete :=
  mbarrier_tx_overflow_violates_balance st h_over

example (st : MBarrierState) (h_def : st.arrivals < st.expectedArrivals) :
    ¬ st.phaseComplete :=
  mbarrier_arrival_deficit_blocks st h_def

example (st : MBarrierState) :
    phaseParity st.advancePhase.completedOcc ≠ phaseParity st.completedOcc :=
  mbarrier_advance_flips_parity st

/-! ## Theorem Family T2: S-Stage Circular Ring Buffer, cp.async.wait_group N & Proxy Fence -/

example (S k1 k2 : Nat) (hsame : slotOf S k1 = slotOf S k2) :
    ringProdBeforeCons k2 k1 ∨ ringConsBeforeProd S k1 k2 :=
  circular_ring_drf S k1 k2 hsame

example (S : Nat) (hS : 1 ≤ S) :
    ∃ k1 k2 : Nat,
      slotOf S k1 = slotOf S k2 ∧
      ¬ (ringProdBeforeCons k2 k1 ∨ k1 + S + 1 ≤ k2) :=
  circular_ring_off_by_one_race S hS

example (S k waitN : Nat) (hS : 2 ≤ S) (hN : waitN + 2 ≤ S) :
    cpAsyncGroupComplete k (k + (S - 1)) waitN :=
  cp_async_wait_group_sound S k waitN hS hN

example (S k : Nat) (hS : 2 ≤ S) :
    ¬ cpAsyncGroupComplete k (k + (S - 1)) (S - 1) :=
  cp_async_wait_group_off_by_one_unsafe S k hS

example (g g_committed : Nat) (h_prior : g < g_committed) :
    cpAsyncGroupComplete g g_committed 0 :=
  cp_async_wait_all_completes g g_committed h_prior

example (hasProxyFence : Bool) :
    proxyVisible ProxyKind.generic ProxyKind.async hasProxyFence ↔ hasProxyFence = true :=
  proxy_cross_boundary_iff_fence hasProxyFence

example :
    ¬ proxyVisible ProxyKind.generic ProxyKind.async false :=
  proxy_missing_fence_unordered

/-! ## Theorem Family T3: Happens-Before DRF Transfer, Uniform-Barrier WF1 & DRed-HB Soundness -/

example (edges : List HBEdge) (sched : Nat → Nat) (hR : RespectsHB edges sched)
    {a b : Nat} (h : HBReach edges a b) :
    sched a < sched b :=
  hb_reach_implies_sched_lt edges sched hR h

example (edges : List HBEdge) (sched : Nat → Nat) (hR : RespectsHB edges sched)
    {a b : Nat} (hord : HBReach edges a b ∨ HBReach edges b a) :
    sched a ≠ sched b :=
  hb_ordered_implies_distinct_time edges sched hR hord

example {a b : Nat} (h : HBReach [] a b) : False :=
  hb_empty_false h

example (edges : List HBEdge) (retractedBar : Nat) {a b : Nat}
    (h : HBReach (retractBarrier edges retractedBar) a b) :
    HBReach edges a b :=
  dred_retract_preserves_subset edges retractedBar h

example (edges : List HBEdge) (retractedBar : Nat) (e : HBEdge)
    (hin : e ∈ retractBarrier edges retractedBar) :
    e.barId ≠ retractedBar :=
  dred_retract_excludes_barrier edges retractedBar e hin

example (a b barId : Nat) :
    ¬ HBReach (retractBarrier [{ src := a, dst := b, barId := barId }] barId) a b :=
  dred_retract_no_ghost_hb a b barId

example (bdim : Nat) (pred : Nat → Bool) (t1 t2 : Nat)
    (h1 : t1 < bdim) (h2 : t2 < bdim) (hne : pred t1 ≠ pred t2) :
    ¬ UniformBarrier bdim pred :=
  divergent_barrier_refutes_wf1 bdim pred t1 t2 h1 h2 hne

example (bdim : Nat) (ctaFlag : Bool) :
    UniformBarrier bdim (fun _ => ctaFlag) :=
  cta_uniform_guard_satisfies_wf1 bdim ctaFlag

example :
    ¬ UniformBarrier 256 (fun tid => decide (tid / 32 < 1)) :=
  warp_early_return_divergent_deadlock

/-! ## Theorem Family T4: Dynamic extern __shared__ Slicing, FWHT128 Butterfly & Emitted Cert Smoke -/

example (a b : SmemInterval) (h : a.hi ≤ b.lo) :
    a.disjoint b :=
  smem_disjoint_of_le a b h

example (d bdim : Nat) :
    let s_ui        : SmemInterval := { lo := 0,            hi := d }
    let s_gi        : SmemInterval := { lo := d,            hi := 2 * d }
    let s_tile_dots : SmemInterval := { lo := 2 * d,        hi := 2 * d + bdim }
    let s_warp_red  : SmemInterval := { lo := 2 * d + bdim, hi := 2 * d + bdim + 8 }
    s_ui.disjoint s_gi ∧
    s_ui.disjoint s_tile_dots ∧
    s_ui.disjoint s_warp_red ∧
    s_gi.disjoint s_tile_dots ∧
    s_gi.disjoint s_warp_red ∧
    s_tile_dots.disjoint s_warp_red :=
  relu_cone_smem_4region_disjoint d bdim

example :
    ∃ addr : Nat,
      ({ lo := 128, hi := 256 } : SmemInterval).contains addr ∧
      ({ lo := 192, hi := 320 } : SmemInterval).contains addr :=
  smem_misoffset_overlap_witness

example (s1 s2 : Nat) :
    butterflyPhaseClock s1 false < butterflyPhaseClock s2 true ∨
    butterflyPhaseClock s2 true < butterflyPhaseClock s1 false :=
  butterfly_double_barrier_rw_ordered s1 s2

example (s1 s2 t1 t2 : Nat) (hdiff : s1 ≠ s2 ∨ t1 ≠ t2) :
    (butterflyPhaseClock s1 true < butterflyPhaseClock s2 true ∨
     butterflyPhaseClock s2 true < butterflyPhaseClock s1 true) ∨
    t1 ≠ t2 :=
  butterfly_double_barrier_ww_ordered s1 s2 t1 t2 hdiff

example :
    ∃ t1 t2 : Nat, t1 < 128 ∧ t2 < 128 ∧ t1 ≠ t2 ∧ Nat.xor t1 1 = t2 :=
  butterfly_missing_bar1_war_witness

example :
    HBReach int4GemvLoopEdges 0 1 ∧
    HBReach int4GemvLoopEdges 1 2 ∧
    HBReach int4GemvLoopEdges 0 2 :=
  emitted_cert_int4_gemv_raw_and_war_ordered

/-! ## Strict Exact Axiom Pinning (`⊆ {propext, Classical.choice, Quot.sound}`, `0 sorryAx`) -/

/-- info: 'KernelGuard.T1.occ_parity_lockstep' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.occ_parity_lockstep

/-- info: 'KernelGuard.T1.occ_step_flips_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.occ_step_flips_parity

/-- info: 'KernelGuard.T1.occ_two_steps_aliases_parity' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.occ_two_steps_aliases_parity

/-- info: 'KernelGuard.T1.mbarrier_producer_ahead_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.mbarrier_producer_ahead_blocks

/-- info: 'KernelGuard.T1.stale_parity_premature_pass_exists' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.stale_parity_premature_pass_exists

/-- info: 'KernelGuard.T1.mbarrier_tx_underflow_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.mbarrier_tx_underflow_blocks

/-- info: 'KernelGuard.T1.mbarrier_tx_overflow_violates_balance' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.mbarrier_tx_overflow_violates_balance

/-- info: 'KernelGuard.T1.mbarrier_arrival_deficit_blocks' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.mbarrier_arrival_deficit_blocks

/-- info: 'KernelGuard.T1.mbarrier_advance_flips_parity' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T1.mbarrier_advance_flips_parity

/-- info: 'KernelGuard.T2.circular_ring_drf' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.circular_ring_drf

/-- info: 'KernelGuard.T2.circular_ring_off_by_one_race' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.circular_ring_off_by_one_race

/-- info: 'KernelGuard.T2.cp_async_wait_group_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.cp_async_wait_group_sound

/-- info: 'KernelGuard.T2.cp_async_wait_group_off_by_one_unsafe' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.cp_async_wait_group_off_by_one_unsafe

/-- info: 'KernelGuard.T2.cp_async_wait_all_completes' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.cp_async_wait_all_completes

/-- info: 'KernelGuard.T2.proxy_cross_boundary_iff_fence' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.proxy_cross_boundary_iff_fence

/-- info: 'KernelGuard.T2.proxy_missing_fence_unordered' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T2.proxy_missing_fence_unordered

/-- info: 'KernelGuard.T3.hb_reach_implies_sched_lt' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.hb_reach_implies_sched_lt

/-- info: 'KernelGuard.T3.hb_ordered_implies_distinct_time' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.hb_ordered_implies_distinct_time

/-- info: 'KernelGuard.T3.hb_empty_false' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.hb_empty_false

/-- info: 'KernelGuard.T3.dred_retract_preserves_subset' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.dred_retract_preserves_subset

/-- info: 'KernelGuard.T3.dred_retract_excludes_barrier' depends on axioms: [propext] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.dred_retract_excludes_barrier

/-- info: 'KernelGuard.T3.dred_retract_no_ghost_hb' depends on axioms: [propext, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.dred_retract_no_ghost_hb

/-- info: 'KernelGuard.T3.divergent_barrier_refutes_wf1' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.divergent_barrier_refutes_wf1

/-- info: 'KernelGuard.T3.cta_uniform_guard_satisfies_wf1' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.cta_uniform_guard_satisfies_wf1

/-- info: 'KernelGuard.T3.warp_early_return_divergent_deadlock' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T3.warp_early_return_divergent_deadlock

/-- info: 'KernelGuard.T4.smem_disjoint_of_le' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.smem_disjoint_of_le

/-- info: 'KernelGuard.T4.relu_cone_smem_4region_disjoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.relu_cone_smem_4region_disjoint

/-- info: 'KernelGuard.T4.smem_misoffset_overlap_witness' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.smem_misoffset_overlap_witness

/-- info: 'KernelGuard.T4.butterfly_double_barrier_rw_ordered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.butterfly_double_barrier_rw_ordered

/-- info: 'KernelGuard.T4.butterfly_double_barrier_ww_ordered' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.butterfly_double_barrier_ww_ordered

/-- info: 'KernelGuard.T4.butterfly_missing_bar1_war_witness' depends on axioms: [propext, Classical.choice] -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.butterfly_missing_bar1_war_witness

/-- info: 'KernelGuard.T4.emitted_cert_int4_gemv_raw_and_war_ordered' does not depend on any axioms -/
#guard_msgs (whitespace := lax) in
#print axioms KernelGuard.T4.emitted_cert_int4_gemv_raw_and_war_ordered

end KernelGuard.Challenge
