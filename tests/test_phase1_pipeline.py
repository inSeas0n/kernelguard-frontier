# SPDX-License-Identifier: MIT
"""Phase-1 End-to-End Verification Gate for KernelGuard (Go DRed-HB + Z3 + Pure-Init Lean 4.37.0, 0 B GPU)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from kernelguard.cohorts import get_all_targets
from kernelguard.orchestrator import (
    audit_single_target,
    check_ollama_zero_vram,
    check_zero_orphan_lean,
    ensure_go_binary,
)
from kernelguard.stats import (
    build_sealed_manifest,
    compute_confusion_matrix,
    paired_bootstrap_speedup,
    verify_sealed_manifest,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = REPO_ROOT / "bench"
AUDIT_RESULTS_PATH = BENCH_DIR / "phase1_audit_results.json"
MANIFEST_PATH = BENCH_DIR / "sealed_manifest.json"
RETRACT_BENCH_PATH = BENCH_DIR / "dred_retract_bench.json"

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"


def test_go_cgo0_binary_exists_and_clean() -> None:
    binary = ensure_go_binary(force_rebuild=False)
    assert binary.exists()
    assert binary.stat().st_size > 100_000
    raw = binary.read_bytes()
    if sys.platform == "win32":
        # Verify zero MinGW / cgo DLL strings embedded in pure CGO_ENABLED=0 Windows PE.
        assert b"msvcrt.dll" not in raw.lower()
        assert b"libgcc_s" not in raw.lower()
    else:
        assert raw[:4] in {b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf"}


def test_cohort_counts_and_sealed_manifest() -> None:
    cohort_a, cohort_b, cohort_c, probe = get_all_targets()
    assert len(cohort_a) >= 14, f"Expected >= 14 real sm_89 Cohort A kernels, got {len(cohort_a)}"
    repos_covered = {t.repo_label for t in cohort_a}
    assert repos_covered == {"SphereLUT", "Cone-RaBitQ", "relu-cone-packing", "ez-lattice"}
    assert len(cohort_b) == 6, f"Expected 6 canonical Cohort B templates, got {len(cohort_b)}"
    assert len(cohort_c) >= 12, f"Expected >= 12 adversarial Cohort C bug classes, got {len(cohort_c)}"
    assert probe.expected_verdict == "UNSUPPORTED_FAIL_CLOSED"

    manifest = build_sealed_manifest([*cohort_a, *cohort_b, *cohort_c, probe])
    ok, msgs = verify_sealed_manifest(manifest)
    assert ok, f"Sealed manifest verification failed: {msgs}"


def test_cohort_b_canonical_async_templates_zero_axiom_certs(tmp_path: Path) -> None:
    _, cohort_b, _, _ = get_all_targets()
    go_bin = ensure_go_binary()
    for target in cohort_b:
        rec = audit_single_target(target, certs_dir=tmp_path, go_bin=go_bin)
        assert rec.go_verdict == "SAFE", (
            f"{target.target_id}: Go returned {rec.go_verdict} ({rec.wf_violations})"
        )
        assert rec.z3_verdict == "SAFE", f"{target.target_id}: Z3 returned {rec.z3_verdict}"
        assert rec.go_z3_parity
        assert rec.lean_verified, f"{target.target_id}: Lean verification failed"
        assert rec.lean_zero_axioms, f"{target.target_id}: Lean cert is NOT zero-axiom"


def test_cohort_c_adversarial_100pct_catch_rate_and_witnesses(tmp_path: Path) -> None:
    _, _, cohort_c, _ = get_all_targets()
    go_bin = ensure_go_binary()
    pairs: list[tuple[str, str]] = []
    for target in cohort_c:
        rec = audit_single_target(target, certs_dir=tmp_path, go_bin=go_bin)
        assert rec.go_verdict == "UNSAFE", f"{target.target_id}: Go FALSE NEGATIVE ({rec.go_verdict})"
        assert rec.z3_verdict == "UNSAFE", f"{target.target_id}: Z3 FALSE NEGATIVE ({rec.z3_verdict})"
        assert rec.go_z3_parity
        assert rec.z3_witness, f"{target.target_id}: missing concrete Z3 counterexample witness"
        assert rec.lean_verified, f"{target.target_id}: Lean refutation failed"
        assert rec.lean_zero_axioms, f"{target.target_id}: Lean refutation is NOT zero-axiom"
        pairs.append((target.expected_verdict, rec.final_verdict))

    cm = compute_confusion_matrix(pairs)
    assert cm.fn == 0, f"Wall H3 violation: {cm.fn} false negatives in Cohort C"
    assert cm.catch_rate == pytest.approx(1.0)


def test_wall_h3_fail_closed_probe(tmp_path: Path) -> None:
    _, _, _, probe = get_all_targets()
    go_bin = ensure_go_binary()
    rec = audit_single_target(probe, certs_dir=tmp_path, go_bin=go_bin)
    assert rec.go_verdict == "UNSUPPORTED_FAIL_CLOSED"
    assert rec.z3_verdict == "UNSUPPORTED_FAIL_CLOSED"
    assert rec.final_verdict == "UNSUPPORTED_FAIL_CLOSED"
    assert rec.go_z3_parity


def test_real_world_discoveries_on_cohort_a(tmp_path: Path) -> None:
    cohort_a, _, _, _ = get_all_targets()
    by_name = {t.kernel_name: t for t in cohort_a}
    go_bin = ensure_go_binary()

    # 1. Genuine WAR data race discovered in read-only relu_cone_sm89.cu (lines 83->103)
    rec_asym = audit_single_target(by_name["asym_cone_grad_tile_sm89"], certs_dir=tmp_path, go_bin=go_bin)
    assert rec_asym.final_verdict == "UNSAFE"
    assert rec_asym.go_z3_parity
    assert rec_asym.wf_violations == []  # 4-region dynamic SMEM slices ARE pairwise disjoint!
    assert rec_asym.unordered_conflicts >= 1
    assert rec_asym.lean_verified and rec_asym.lean_zero_axioms

    # 2. Explicit WF1 launch precondition discovered in read-only build_lut_generic_f32_kernel
    rec_lut = audit_single_target(by_name["build_lut_generic_f32_kernel"], certs_dir=tmp_path, go_bin=go_bin)
    assert rec_lut.final_verdict == "SAFE"
    assert rec_lut.go_z3_parity
    assert any("blockDim.x <= 128" in p for p in rec_lut.preconditions)
    assert rec_lut.lean_verified and rec_lut.lean_zero_axioms


def test_sealed_audit_artifacts_and_bootstrap_stats() -> None:
    assert MANIFEST_PATH.exists(), "Run bench/run_phase1_audit.py first to produce sealed_manifest.json"
    assert AUDIT_RESULTS_PATH.exists(), "Missing bench/phase1_audit_results.json"
    assert RETRACT_BENCH_PATH.exists(), "Missing bench/dred_retract_bench.json"

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    ok, msgs = verify_sealed_manifest(manifest)
    assert ok, f"Post-audit manifest drift: {msgs}"

    audit = json.loads(AUDIT_RESULTS_PATH.read_text(encoding="utf-8"))
    walls = audit["walls"]
    assert walls["H1_zero_gpu_vram"] is True
    assert walls["H1_ollama_size_vram_bytes"] == 0
    assert walls["H2_all_lean_certs_verified"] is True
    assert walls["H2_all_lean_certs_zero_axioms"] is True
    assert walls["H2_zero_orphan_lean_exe"] is True
    assert walls["H3_fail_closed_probe_passed"] is True
    assert walls["H4_go_z3_parity_100pct"] is True
    assert walls["H4_dred_zero_ghost_edges"] is True

    cm_c = audit["confusion_matrix_cohort_c"]
    assert cm_c["fn"] == 0
    assert cm_c["catch_rate"] == pytest.approx(1.0)
    assert cm_c["tp"] >= 12

    cm_abc = audit["confusion_matrix_abc"]
    assert cm_abc["fn"] == 0
    assert cm_abc["fp"] == 0

    bench = json.loads(RETRACT_BENCH_PATH.read_text(encoding="utf-8"))
    raw = bench["raw"]
    assert raw["trajectories"] == 100
    assert raw["total_ghost_edges"] == 0
    assert raw["all_exact_parity"] is True

    boot = bench["bootstrap_summary"]
    assert boot["n_boot"] == 5000
    sp_p50 = boot["paired_speedup_ratio"]["p50"]
    assert sp_p50["ci95_low"] <= sp_p50["point"] <= sp_p50["ci95_high"]
    assert sp_p50["point"] > 1.0

    # Direct paired_bootstrap_speedup unit sanity check
    sanity = paired_bootstrap_speedup([100.0, 120.0, 110.0], [500.0, 600.0, 550.0], n_boot=500, seed=7)
    assert sanity["paired_speedup_ratio"]["p50"]["point"] == pytest.approx(5.0)


def test_walls_h1_h2_live_host_hygiene() -> None:
    vram_ok, vram_bytes = check_ollama_zero_vram()
    assert vram_ok and vram_bytes == 0, f"Wall H1 violation: Ollama size_vram={vram_bytes}"
    lean_clean, orphan_count = check_zero_orphan_lean()
    assert lean_clean and orphan_count == 0, f"Wall H2 violation: {orphan_count} orphan lean.exe processes"
