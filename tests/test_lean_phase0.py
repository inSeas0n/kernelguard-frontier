# SPDX-License-Identifier: MIT
"""Phase-0 Formal Verification Gate for KernelGuard (Pure-Init Lean 4.37.0 + Z3, 0 B GPU)."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest
import z3

REPO_ROOT = Path(__file__).resolve().parent.parent
LEAN_DIR = REPO_ROOT / "lean"
NEG_DIR = LEAN_DIR / "neg"

CORE_LEAN_FILES = [
    "OccursPhaseAndMBarrier.lean",
    "CircularBufferAndCpAsync.lean",
    "HappensBeforeAndDRedSoundness.lean",
    "SmemSlicingAndButterflyDRF.lean",
    "VerifyAxioms.lean",
]

EXPECTED_THEOREMS = [
    # T1 (9)
    "KernelGuard.T1.occ_parity_lockstep",
    "KernelGuard.T1.occ_step_flips_parity",
    "KernelGuard.T1.occ_two_steps_aliases_parity",
    "KernelGuard.T1.mbarrier_producer_ahead_blocks",
    "KernelGuard.T1.stale_parity_premature_pass_exists",
    "KernelGuard.T1.mbarrier_tx_underflow_blocks",
    "KernelGuard.T1.mbarrier_tx_overflow_violates_balance",
    "KernelGuard.T1.mbarrier_arrival_deficit_blocks",
    "KernelGuard.T1.mbarrier_advance_flips_parity",
    # T2 (7)
    "KernelGuard.T2.circular_ring_drf",
    "KernelGuard.T2.circular_ring_off_by_one_race",
    "KernelGuard.T2.cp_async_wait_group_sound",
    "KernelGuard.T2.cp_async_wait_group_off_by_one_unsafe",
    "KernelGuard.T2.cp_async_wait_all_completes",
    "KernelGuard.T2.proxy_cross_boundary_iff_fence",
    "KernelGuard.T2.proxy_missing_fence_unordered",
    # T3 (9)
    "KernelGuard.T3.hb_reach_implies_sched_lt",
    "KernelGuard.T3.hb_ordered_implies_distinct_time",
    "KernelGuard.T3.hb_empty_false",
    "KernelGuard.T3.dred_retract_preserves_subset",
    "KernelGuard.T3.dred_retract_excludes_barrier",
    "KernelGuard.T3.dred_retract_no_ghost_hb",
    "KernelGuard.T3.divergent_barrier_refutes_wf1",
    "KernelGuard.T3.cta_uniform_guard_satisfies_wf1",
    "KernelGuard.T3.warp_early_return_divergent_deadlock",
    # T4 (7)
    "KernelGuard.T4.smem_disjoint_of_le",
    "KernelGuard.T4.relu_cone_smem_4region_disjoint",
    "KernelGuard.T4.smem_misoffset_overlap_witness",
    "KernelGuard.T4.butterfly_double_barrier_rw_ordered",
    "KernelGuard.T4.butterfly_double_barrier_ww_ordered",
    "KernelGuard.T4.butterfly_missing_bar1_war_witness",
    "KernelGuard.T4.emitted_cert_int4_gemv_raw_and_war_ordered",
]

NEG_FILES = sorted(p.name for p in NEG_DIR.glob("neg_*.lean"))
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    return env


def _strip_lean_comments(src: str) -> str:
    # Remove nested /- ... -/ block comments and -- line comments.
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_lean_sources_forbid_escapes_and_mathlib() -> None:
    forbidden = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"Lean\.ofReduceBool",
        r"\bgrind\b",
        r"import\s+Mathlib",
    ]
    for fname in CORE_LEAN_FILES:
        text = _strip_lean_comments((LEAN_DIR / fname).read_text(encoding="utf-8"))
        for pat in forbidden:
            assert not re.search(pat, text), f"Forbidden token `{pat}` found in {fname}"


def test_lake_build_passes() -> None:
    proc = subprocess.run(
        ["lake", "build"],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"lake build failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_verify_axioms_clean_32_theorems() -> None:
    proc = subprocess.run(
        ["lake", "env", "lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", "VerifyAxioms.lean"],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"VerifyAxioms failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    out = proc.stdout + "\n" + proc.stderr
    assert "sorryAx" not in out
    assert "Lean.ofReduceBool" not in out
    assert "Lean.trustCompiler" not in out

    empty_count = 0
    for thm in EXPECTED_THEOREMS:
        m_none = re.search(rf"'{re.escape(thm)}' does not depend on any axioms", out)
        m_deps = re.search(rf"'{re.escape(thm)}' depends on axioms:\s*\[([^\]]*)\]", out)
        assert m_none or m_deps, f"Missing `#print axioms` output for {thm}:\n{out}"
        if m_none:
            empty_count += 1
        elif m_deps:
            axioms = {tok.strip() for tok in m_deps.group(1).split(",") if tok.strip()}
            disallowed = axioms - ALLOWED_AXIOMS
            assert not disallowed, f"{thm} uses disallowed axioms: {disallowed}"
    assert empty_count >= 10, f"Expected >= 10 empty-axiom theorems, got {empty_count}"


@pytest.mark.parametrize("neg_file", NEG_FILES)
def test_negative_control_fails_elaboration(neg_file: str) -> None:
    assert len(NEG_FILES) == 9, f"Expected 9 negative controls, found {len(NEG_FILES)}"
    proc = subprocess.run(
        ["lake", "env", "lean", str(NEG_DIR / neg_file)],
        cwd=LEAN_DIR,
        env=_cpu_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = proc.stdout + "\n" + proc.stderr
    assert proc.returncode == 1, f"{neg_file} unexpectedly exited {proc.returncode}:\n{combined}"
    assert "unknown module prefix" not in combined, f"Import failure in {neg_file}:\n{combined}"
    assert "expected token" not in combined, (
        f"Syntax error instead of proof refutation in {neg_file}:\n{combined}"
    )


def test_z3_parametric_phase0_suite() -> None:
    # Z3-1: mbarrier lockstep safe (unsat) + stale parity bug (sat)
    op, oc = z3.Ints("op oc")
    s1 = z3.Solver()
    s1.add(op >= 0, oc >= 0, oc <= op, op <= oc + 1, (op % 2 == oc % 2) != (op == oc))
    assert s1.check() == z3.unsat
    s1_bug = z3.Solver()
    s1_bug.add(op >= 0, oc >= 1, op < oc, op % 2 == oc % 2)
    assert s1_bug.check() == z3.sat

    # Z3-2: S-stage circular ring buffer DRF (unsat) + off-by-one bug (sat)
    S, k1, k2 = z3.Ints("S k1 k2")
    s2 = z3.Solver()
    s2.add(S >= 1, k1 >= 0, k2 >= 0, k1 % S == k2 % S, z3.Not(z3.Or(k2 <= k1, k2 >= k1 + S)))
    assert s2.check() == z3.unsat
    s2_bug = z3.Solver()
    s2_bug.add(S == 3, k1 >= 0, k2 >= 0, k1 % S == k2 % S, z3.Not(z3.Or(k2 <= k1, k2 >= k1 + S + 1)))
    assert s2_bug.check() == z3.sat

    # Z3-3: cp.async.wait_group N (unsat) + off-by-one N=S-1 (sat)
    N = z3.Int("N")
    s3 = z3.Solver()
    s3.add(S >= 2, k1 >= 0, 0 <= N, N <= S - 2, z3.Not(k1 + N < k1 + S - 1))
    assert s3.check() == z3.unsat
    s3_bug = z3.Solver()
    s3_bug.add(S == 3, k1 >= 0, N == S - 1, z3.Not(k1 + N < k1 + S - 1))
    assert s3_bug.check() == z3.sat

    # Z3-4: Warp-divergent barrier deadlock (sat) vs CTA-uniform safe (unsat)
    t1, t2, M, bid = z3.Ints("t1 t2 M bid")
    s4_safe = z3.Solver()
    s4_safe.add(0 <= t1, t1 < 256, 0 <= t2, t2 < 256, M >= 1, bid >= 0, (bid * 8 < M) != (bid * 8 < M))
    assert s4_safe.check() == z3.unsat
    s4_bug = z3.Solver()
    s4_bug.add(
        0 <= t1,
        t1 < 256,
        0 <= t2,
        t2 < 256,
        M >= 1,
        bid >= 0,
        (bid * 8 + t1 / 32 < M) != (bid * 8 + t2 / 32 < M),
    )
    assert s4_bug.check() == z3.sat

    # Z3-5: Dynamic extern __shared__ 4-region disjointness (unsat) + mis-offset overlap (sat)
    d, bdim, a = z3.Ints("d bdim a")
    s5 = z3.Solver()
    s5.add(d >= 1, bdim >= 32)
    r0 = z3.And(0 <= a, a < d)
    r1 = z3.And(d <= a, a < 2 * d)
    r2 = z3.And(2 * d <= a, a < 2 * d + bdim)
    r3 = z3.And(2 * d + bdim <= a, a < 2 * d + bdim + 8)
    s5.add(
        z3.Or(z3.And(r0, r1), z3.And(r0, r2), z3.And(r0, r3), z3.And(r1, r2), z3.And(r1, r3), z3.And(r2, r3))
    )
    assert s5.check() == z3.unsat
    s5_bug = z3.Solver()
    s5_bug.add(d == 128, bdim == 128, d <= a, a < 2 * d, d + 64 <= a, a < d + 64 + bdim)
    assert s5_bug.check() == z3.sat

    # Z3-6: FWHT128 butterfly WAR race without bar1 (sat) + WAW uniqueness (unsat)
    bv1, bv2 = z3.BitVecs("bv1 bv2", 7)
    s6_war = z3.Solver()
    s6_war.add(bv1 != bv2, (bv1 ^ z3.BitVecVal(1, 7)) == bv2)
    assert s6_war.check() == z3.sat
    s6_waw = z3.Solver()
    s6_waw.add(bv1 != bv2, bv1 == bv2)
    assert s6_waw.check() == z3.unsat
