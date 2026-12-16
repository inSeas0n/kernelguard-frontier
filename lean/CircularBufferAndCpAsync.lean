/-
  SPDX-License-Identifier: CC0-1.0
  KernelGuard Phase-0 Module T2: S-Stage Circular Ring Buffer, cp.async.wait_group N & Async Proxy Fence
  Pure Init-only Lean 4.37.0 (zero Mathlib, zero sorry, zero native_decide, zero grind).

  Proves universal parametric Data-Race Freedom for:
    1. Any S-stage (S >= 1) warp-specialized producer/consumer circular SMEM ring buffer
       guarded by full_bar[k % S] and empty_bar[k % S], PLUS off-by-one wrap race witness.
    2. PTX ISA 9.7.10.28 cp.async.commit_group / cp.async.wait_group N completion ordering
       for any S >= 2, N <= S - 2, PLUS off-by-one wait_group (S - 1) in-flight race proof.
    3. Cross-proxy (generic <-> async) shared-memory visibility requiring fence.proxy.async.
-/

namespace KernelGuard.T2

/-- Circular ring buffer slot assigned to loop iteration `k` across `S` pipeline stages. -/
def slotOf (S k : Nat) : Nat := k % S

/-- Producer-before-consumer happens-before edge via `full_bar[k % S]` + sequential program order. -/
def ringProdBeforeCons (k_prod k_cons : Nat) : Prop := k_prod ≤ k_cons

/-- Consumer-before-producer happens-before edge via `empty_bar[k % S]` across `S`-stage wrap. -/
def ringConsBeforeProd (S k_cons k_prod : Nat) : Prop := k_cons + S ≤ k_prod

/--
  T2.1 (Universal S-Stage Circular Ring-Buffer DRF Theorem):
  For ANY stage count `S >= 1` and ANY producer iteration `k2` and consumer iteration `k1`
  accessing the same SMEM slot (`k1 % S = k2 % S`), the pair of mbarrier ordering constraints
  (`k2 <= k1` via full_bar, `k1 + S <= k2` via empty_bar) strictly totally orders the conflict.
-/
theorem circular_ring_drf
    (S k1 k2 : Nat)
    (hsame : slotOf S k1 = slotOf S k2) :
    ringProdBeforeCons k2 k1 ∨ ringConsBeforeProd S k1 k2 := by
  unfold slotOf at hsame
  unfold ringProdBeforeCons ringConsBeforeProd
  have h1 : S * (k1 / S) + k1 % S = k1 := Nat.div_add_mod k1 S
  have h2 : S * (k2 / S) + k2 % S = k2 := Nat.div_add_mod k2 S
  if hq : k2 / S ≤ k1 / S then
    apply Or.inl
    have hmul : S * (k2 / S) ≤ S * (k1 / S) := Nat.mul_le_mul_left S hq
    omega
  else
    apply Or.inr
    have hlt : k1 / S + 1 ≤ k2 / S := by omega
    have hmul : S * (k1 / S + 1) ≤ S * (k2 / S) := Nat.mul_le_mul_left S hlt
    have hsucc : S * (k1 / S + 1) = S * (k1 / S) + S := Nat.mul_succ S (k1 / S)
    omega

/--
  T2.2 (Circular Ring-Buffer Off-by-One Wrap Race Witness — Z3-2 Bug Theorem):
  If empty_bar is released/waited one iteration late (`k1 + S + 1 <= k2`),
  then for every `S >= 1` there exist conflicting same-slot iterations `(0, S)` left unordered.
-/
theorem circular_ring_off_by_one_race
    (S : Nat)
    (hS : 1 ≤ S) :
    ∃ k1 k2 : Nat,
      slotOf S k1 = slotOf S k2 ∧
      ¬ (ringProdBeforeCons k2 k1 ∨ k1 + S + 1 ≤ k2) := by
  refine ⟨0, S, ?_, ?_⟩
  · simp [slotOf]
  · simp [ringProdBeforeCons]
    omega

/--
  PTX ISA 9.7.10.28: After `g_committed` cp.async.commit_group calls (indexing groups `0 .. g_committed - 1`),
  `cp.async.wait_group waitN` guarantees completion of group `g` iff `g + waitN < g_committed`.
-/
def cpAsyncGroupComplete (g g_committed waitN : Nat) : Prop :=
  g + waitN < g_committed

/--
  T2.3 (Universal cp.async.wait_group N Pipeline Soundness):
  In an `S`-stage prefetch pipeline (`S >= 2`) with `S - 1` prefetched stages committed prior to
  consuming stage `k` (`g_committed = k + (S - 1)`), any `waitN <= S - 2` guarantees stage `k` is complete.
-/
theorem cp_async_wait_group_sound
    (S k waitN : Nat)
    (hS : 2 ≤ S)
    (hN : waitN + 2 ≤ S) :
    cpAsyncGroupComplete k (k + (S - 1)) waitN := by
  simp [cpAsyncGroupComplete]
  omega

/--
  T2.4 (Off-by-One wait_group (S - 1) In-Flight Read Race — Z3-3 Bug Theorem):
  Waiting with `waitN = S - 1` in an `S`-stage pipeline leaves the oldest stage `k` in-flight.
-/
theorem cp_async_wait_group_off_by_one_unsafe
    (S k : Nat)
    (_hS : 2 ≤ S) :
    ¬ cpAsyncGroupComplete k (k + (S - 1)) (S - 1) := by
  simp [cpAsyncGroupComplete]

/-- T2.5 (cp.async.wait_all Equivalent to wait_group 0 Completes All Prior Groups): -/
theorem cp_async_wait_all_completes
    (g g_committed : Nat)
    (h_prior : g < g_committed) :
    cpAsyncGroupComplete g g_committed 0 := by
  simp [cpAsyncGroupComplete]
  omega

/-- PTX memory proxy domains for shared::cta visibility. -/
inductive ProxyKind where
  | generic
  | async
  deriving DecidableEq, Repr

/--
  Cross-proxy visibility predicate:
  Accesses within the same proxy observe program/barrier order directly;
  crossing between `generic` and `async` proxies requires an explicit `fence.proxy.async`.
-/
def proxyVisible (p1 p2 : ProxyKind) (hasProxyFence : Bool) : Prop :=
  p1 = p2 ∨ hasProxyFence = true

/-- T2.6 (Cross-Proxy Handoff Requires Explicit fence.proxy.async): -/
theorem proxy_cross_boundary_iff_fence (hasProxyFence : Bool) :
    proxyVisible ProxyKind.generic ProxyKind.async hasProxyFence ↔ hasProxyFence = true := by
  constructor
  · intro h
    cases h with
    | inl heq => cases heq
    | inr hf  => exact hf
  · intro hf
    exact Or.inr hf

/-- T2.7 (Missing fence.proxy.async Leaves Generic->Async Handoff Unordered): -/
theorem proxy_missing_fence_unordered :
    ¬ proxyVisible ProxyKind.generic ProxyKind.async false := by
  intro h
  cases h with
  | inl heq => cases heq
  | inr hf  => cases hf

end KernelGuard.T2
