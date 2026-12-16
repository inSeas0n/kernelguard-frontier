# SPDX-License-Identifier: MIT
"""Drop-In CLI entrypoint (`kernelguard`) for Proof-Carrying GPU Kernel Verification (0 B GPU)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from kernelguard.orchestrator import REPO_ROOT, receipt_to_dict
from kernelguard.shim import verify_file


def _cmd_verify(args: argparse.Namespace) -> int:
    receipts = verify_file(
        args.file,
        kernel=args.kernel,
        emit_lean_dir=args.emit_lean,
        require_lean=args.require_lean,
        cache=False,
    )
    payload = [receipt_to_dict(r) for r in receipts]

    if args.json:
        print(json.dumps({"file": str(Path(args.file).resolve()), "receipts": payload}, indent=2))
    else:
        for r in receipts:
            lean_tag = (
                f" | Lean 4.37.0: {'VERIFIED (0 axioms)' if (r.lean_verified and r.lean_zero_axioms) else 'FAILED'} ({r.lean_ms:.0f} ms)"
                if (args.emit_lean or args.require_lean)
                else ""
            )
            pre_tag = f" | Preconditions: {', '.join(r.preconditions)}" if r.preconditions else ""
            wf_tag = f" | WF Violations: {', '.join(r.wf_violations)}" if r.wf_violations else ""
            print(
                f"[{r.final_verdict}] {r.kernel_name} "
                f"(Go={r.go_verdict} {r.go_ms:.1f}ms, Z3={r.z3_verdict} {r.z3_ms:.1f}ms, "
                f"barriers={r.active_barriers}, ordered={r.ordered_conflicts}, unordered={r.unordered_conflicts})"
                f"{lean_tag}{pre_tag}{wf_tag}"
            )
            if r.z3_witness:
                print(f"  Z3 Witness: {json.dumps(r.z3_witness)}")

    if any(r.final_verdict == "UNSAFE" for r in receipts):
        return 1
    if any(r.final_verdict == "UNSUPPORTED_FAIL_CLOSED" for r in receipts) and not args.allow_unsupported:
        return 2
    return 0


def _cmd_audit_summary(args: argparse.Namespace) -> int:
    audit_path = REPO_ROOT / "bench" / "phase1_audit_results.json"
    if not audit_path.exists():
        print(f"Audit results not found: {audit_path}", file=sys.stderr)
        return 1
    data = json.loads(audit_path.read_text(encoding="utf-8"))
    summary = {
        "schema_version": data["schema_version"],
        "manifest_sha256": data["manifest_sha256"],
        "manifest_verified_zero_drift": data["manifest_verified_zero_drift"],
        "walls": data["walls"],
        "cohort_counts": data["cohort_counts"],
        "confusion_matrix_abc": data["confusion_matrix_abc"],
        "latency_ms_abc": data["latency_ms_abc"],
        "dred_retract_speedup": data["dred_retract_benchmark"]["bootstrap_summary"]["paired_speedup_ratio"],
    }
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0

    cm = summary["confusion_matrix_abc"]
    lat = summary["latency_ms_abc"]
    sp = summary["dred_retract_speedup"]
    print("=== KernelGuard Sealed Phase-1 Audit Summary (0 B GPU) ===")
    print(f"Manifest SHA-256: {summary['manifest_sha256']} (zero_drift={summary['manifest_verified_zero_drift']})")
    print(
        f"Cohorts: A={summary['cohort_counts']['A_real_sm89']} real sm_89, "
        f"B={summary['cohort_counts']['B_canonical_async']} async, "
        f"C={summary['cohort_counts']['C_adversarial_bugs']} bugs + "
        f"{summary['cohort_counts']['H3_fail_closed_probes']} fail-closed probe"
    )
    print(
        f"Confusion Matrix (A+B+C): TP={cm['tp']} FP={cm['fp']} TN={cm['tn']} FN={cm['fn']} "
        f"| Catch={cm['catch_rate'] * 100:.1f}% Precision={cm['precision'] * 100:.1f}%"
    )
    print(f"Latency p50: Go={lat['go_p50']:.2f} ms | Z3={lat['z3_p50']:.2f} ms | Lean 4.37.0 (0-axiom)={lat['lean_p50']:.0f} ms")
    print(
        f"DRed-HB Speedup (100 traj x 20 edits, 0 ghosts): "
        f"p50={sp['p50']['point']:.1f}x [{sp['p50']['ci95_low']:.1f}x, {sp['p50']['ci95_high']:.1f}x], "
        f"p95={sp['p95']['point']:.1f}x"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kernelguard",
        description="Proof-Carrying Warp-Specialized & Async GPU Kernel Verifier (Go DRed-HB + Z3 + Lean 4.37.0)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify one or all __global__ CUDA kernels in a .cu file")
    p_ver.add_argument("file", help="Path to CUDA .cu source file")
    p_ver.add_argument("--kernel", default=None, help="Specific __global__ kernel name (default: all discovered)")
    p_ver.add_argument("--emit-lean", default=None, help="Directory to write standalone zero-axiom Lean 4.37.0 certs")
    p_ver.add_argument("--require-lean", action="store_true", help="Verify standalone Lean 4.37.0 certs in temp dir")
    p_ver.add_argument("--allow-unsupported", action="store_true", help="Exit 0 instead of 2 on UNSUPPORTED_FAIL_CLOSED")
    p_ver.add_argument("--json", action="store_true", help="Emit JSON receipts")
    p_ver.set_defaults(func=_cmd_verify)

    p_sum = sub.add_parser("audit-summary", help="Print sealed Phase-1 3-cohort audit summary")
    p_sum.add_argument("--json", action="store_true")
    p_sum.set_defaults(func=_cmd_audit_summary)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
