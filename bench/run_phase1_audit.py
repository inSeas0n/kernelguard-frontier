# SPDX-License-Identifier: MIT
"""Sealed-Manifest 3-Cohort KernelGuard Audit + 100-Trajectory DRed-HB Repair Benchmark (0 B GPU)."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure src/ is importable when run directly as `python bench/run_phase1_audit.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONUTF8"] = "1"

from kernelguard.cohorts import get_all_targets
from kernelguard.orchestrator import (
    audit_single_target,
    check_ollama_zero_vram,
    check_zero_orphan_lean,
    ensure_go_binary,
    receipt_to_dict,
    run_retract_benchmark,
)
from kernelguard.stats import (
    build_sealed_manifest,
    compute_confusion_matrix,
    paired_bootstrap_speedup,
    quantile,
    verify_sealed_manifest,
)

BENCH_DIR = REPO_ROOT / "bench"
MANIFEST_PATH = BENCH_DIR / "sealed_manifest.json"
CERTS_DIR = BENCH_DIR / "certs"
AUDIT_REPORT_PATH = BENCH_DIR / "phase1_audit_results.json"
RETRACT_BENCH_PATH = BENCH_DIR / "dred_retract_bench.json"


def run_full_phase1_audit(
    *,
    trajectories: int = 100,
    edits_per_trajectory: int = 20,
    n_boot: int = 5000,
    seed: int = 20261215,
) -> dict[str, Any]:
    """Execute the full sealed-manifest 3-cohort audit and 100-trajectory DRed-HB repair bench."""
    # Wall H1 pre-check: 0 B GPU VRAM on Ollama
    vram_ok, vram_bytes = check_ollama_zero_vram()
    if not vram_ok:
        raise RuntimeError(f"Wall H1 violation: Ollama reports size_vram = {vram_bytes} B != 0")

    # 1. Materialize Cohort B & C templates inside bench/templates/ and collect Cohort A (read-only!)
    cohort_a, cohort_b, cohort_c, fail_closed_probe = get_all_targets()
    all_targets = [*cohort_a, *cohort_b, *cohort_c, fail_closed_probe]

    # 2. Wall H5: Seal SHA-256 hashes of ALL input .cu sources BEFORE any timed verification!
    manifest = build_sealed_manifest(all_targets, out_path=MANIFEST_PATH)

    # 3. Ensure pure CGO_ENABLED=0 Go binary is built
    go_bin = ensure_go_binary(force_rebuild=False)

    # 4. Run 3-Stage Proof-Carrying Pipeline across every target in Cohorts A, B, C, and H3 probe
    receipts = []
    for target in all_targets:
        rec = audit_single_target(target, certs_dir=CERTS_DIR, go_bin=go_bin)
        receipts.append(rec)

    # 5. Re-verify sealed SHA-256 manifest AFTER audit (proves 0 bytes modified in sibling repos!)
    sealed_ok, drift_msgs = verify_sealed_manifest(manifest)
    if not sealed_ok:
        raise RuntimeError(f"Sealed manifest drift detected after audit: {drift_msgs}")

    # 6. Compute exact confusion matrices (full A+B+C and Cohort C adversarial red-team alone)
    abc_receipts = [r for r in receipts if r.cohort in {"A", "B", "C"}]
    c_receipts = [r for r in receipts if r.cohort == "C"]
    h3_receipts = [r for r in receipts if r.cohort == "FAIL_CLOSED"]

    cm_abc = compute_confusion_matrix([(r.expected_verdict, r.final_verdict) for r in abc_receipts])
    cm_c = compute_confusion_matrix([(r.expected_verdict, r.final_verdict) for r in c_receipts])

    # Full-denominator latency summaries across Cohorts A+B+C
    go_ms_all = [r.go_ms for r in abc_receipts]
    z3_ms_all = [r.z3_ms for r in abc_receipts]
    lean_ms_all = [r.lean_ms for r in abc_receipts if r.lean_verified]

    # 7. Run 100-trajectory DRed-HB vs From-Scratch Rebuild incremental repair latency benchmark
    retract_raw = run_retract_benchmark(
        [*cohort_a, *cohort_b],
        trajectories=trajectories,
        edits_per_trajectory=edits_per_trajectory,
        seed=seed,
        go_bin=go_bin,
    )
    records = retract_raw["records"]
    dred_per_edit = [float(r["dred_per_edit_ns"]) for r in records]
    rebuild_per_edit = [float(r["rebuild_per_edit_ns"]) for r in records]
    retract_stats = paired_bootstrap_speedup(dred_per_edit, rebuild_per_edit, n_boot=n_boot, seed=seed)

    retract_payload = {
        "raw": retract_raw,
        "bootstrap_summary": retract_stats,
    }
    RETRACT_BENCH_PATH.write_text(json.dumps(retract_payload, indent=2) + "\n", encoding="utf-8")

    # 8. Post-audit Walls H1 & H2 checks: 0 orphan lean.exe and 0 B GPU VRAM
    lean_clean, orphan_lean_count = check_zero_orphan_lean()
    vram_ok_post, vram_bytes_post = check_ollama_zero_vram()

    summary: dict[str, Any] = {
        "schema_version": "kernelguard-phase1-audit-v1",
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_verified_zero_drift": sealed_ok,
        "walls": {
            "H1_zero_gpu_vram": vram_ok and vram_ok_post,
            "H1_ollama_size_vram_bytes": vram_bytes_post,
            "H2_all_lean_certs_verified": all(r.lean_verified for r in abc_receipts),
            "H2_all_lean_certs_zero_axioms": all(r.lean_zero_axioms for r in abc_receipts),
            "H2_zero_orphan_lean_exe": lean_clean,
            "H2_orphan_lean_count": orphan_lean_count,
            "H3_fail_closed_probe_passed": all(
                r.final_verdict == "UNSUPPORTED_FAIL_CLOSED" and r.go_z3_parity for r in h3_receipts
            ),
            "H4_go_z3_parity_100pct": all(r.go_z3_parity for r in receipts),
            "H4_dred_zero_ghost_edges": retract_raw["total_ghost_edges"] == 0
            and retract_raw["all_exact_parity"],
        },
        "cohort_counts": {
            "A_real_sm89": len(cohort_a),
            "B_canonical_async": len(cohort_b),
            "C_adversarial_bugs": len(cohort_c),
            "H3_fail_closed_probes": len(h3_receipts),
        },
        "confusion_matrix_abc": asdict(cm_abc),
        "confusion_matrix_cohort_c": asdict(cm_c),
        "latency_ms_abc": {
            "go_p50": quantile(go_ms_all, 0.50),
            "go_p95": quantile(go_ms_all, 0.95),
            "z3_p50": quantile(z3_ms_all, 0.50),
            "z3_p95": quantile(z3_ms_all, 0.95),
            "lean_p50": quantile(lean_ms_all, 0.50),
            "lean_p95": quantile(lean_ms_all, 0.95),
            "lean_max": max(lean_ms_all),
        },
        "dred_retract_benchmark": {
            "trajectories": retract_raw["trajectories"],
            "edits_per_trajectory": retract_raw["edits_per_trajectory"],
            "total_ghost_edges": retract_raw["total_ghost_edges"],
            "all_exact_parity": retract_raw["all_exact_parity"],
            "bootstrap_summary": retract_stats,
        },
        "receipts": [receipt_to_dict(r) for r in receipts],
    }

    AUDIT_REPORT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    res = run_full_phase1_audit()
    cm_abc = res["confusion_matrix_abc"]
    cm_c = res["confusion_matrix_cohort_c"]
    lat = res["latency_ms_abc"]
    sp = res["dred_retract_benchmark"]["bootstrap_summary"]["paired_speedup_ratio"]["p50"]
    print(
        json.dumps(
            {
                "walls": res["walls"],
                "cohort_counts": res["cohort_counts"],
                "cm_abc": cm_abc,
                "cm_cohort_c": cm_c,
                "latency_ms_abc": {k: round(v, 3) for k, v in lat.items()},
                "dred_speedup_p50": {
                    "point": round(sp["point"], 3),
                    "ci95": [round(sp["ci95_low"], 3), round(sp["ci95_high"], 3)],
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
