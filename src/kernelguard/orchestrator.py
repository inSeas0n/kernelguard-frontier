# SPDX-License-Identifier: MIT
"""End-to-end 3-Stage Proof-Carrying KernelGuard Orchestrator (Go DRed-HB -> Z3 -> Lean 4.37.0, 0 B GPU)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from kernelguard.cohorts import KernelAuditTarget
from kernelguard.z3_oracle import verify_kernel_parametric

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
GO_DIR = REPO_ROOT / "go"
GO_BINARY = GO_DIR / ("kernelguard.exe" if sys.platform == "win32" else "kernelguard")
DEFAULT_CERTS_DIR = REPO_ROOT / "bench" / "certs"


def _rel_posix(path: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _cpu_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    env["PYTHONUTF8"] = "1"
    return env


def ensure_go_binary(force_rebuild: bool = False) -> Path:
    """Ensure CGO_ENABLED=0 kernelguard.exe is built and up to date."""
    if GO_BINARY.exists() and not force_rebuild:
        return GO_BINARY
    env = _cpu_env()
    env["CGO_ENABLED"] = "0"
    proc = subprocess.run(
        ["go", "build", "-trimpath", "-o", str(GO_BINARY), "./cmd/kernelguard"],
        cwd=GO_DIR,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"CGO_ENABLED=0 go build failed:\n{proc.stdout}\n{proc.stderr}")
    return GO_BINARY


@dataclass
class KernelAuditReceipt:
    """Full 3-stage verification receipt for a single audited kernel."""

    cohort: str
    target_id: str
    repo_label: str
    kernel_name: str
    source_file: str
    source_sha256: str
    category: str
    expected_verdict: str
    go_verdict: str
    z3_verdict: str
    final_verdict: str
    go_z3_parity: bool
    matches_expected: bool
    go_ms: float
    z3_ms: float
    lean_ms: float
    lean_verified: bool
    lean_zero_axioms: bool
    lean_theorem: str
    lean_cert_path: str
    active_barriers: int
    ordered_conflicts: int
    unordered_conflicts: int
    wf_violations: list[str] = field(default_factory=list)
    preconditions: list[str] = field(default_factory=list)
    z3_witness: dict[str, Any] = field(default_factory=dict)
    description: str = ""


def verify_lean_cert_standalone(lean_path: Path, expected_theorem: str) -> tuple[bool, bool, float, str]:
    """Run standalone `lean -D warningAsError=true -D warn.sorry=true` and check empty axioms."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        ["lean", "-D", "warningAsError=true", "-D", "warn.sorry=true", str(lean_path)],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out = proc.stdout + "\n" + proc.stderr
    if proc.returncode != 0:
        return False, False, elapsed_ms, out
    if "sorryAx" in out or "Lean.ofReduceBool" in out or "Lean.trustCompiler" in out:
        return False, False, elapsed_ms, out
    zero_ax_pat = rf"'{re.escape(expected_theorem)}' does not depend on any axioms"
    is_zero_ax = re.search(zero_ax_pat, out) is not None
    return True, is_zero_ax, elapsed_ms, out


def audit_single_target(
    target: KernelAuditTarget,
    *,
    certs_dir: Path = DEFAULT_CERTS_DIR,
    go_bin: Path | None = None,
) -> KernelAuditReceipt:
    """Run Go DRed-HB -> Z3 parametric oracle -> Lean 4.37.0 cert verification on one target."""
    binary = go_bin or ensure_go_binary()
    certs_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Go lifter + DRed-HB + WF1-WF5
    proc_v = subprocess.run(
        [
            str(binary),
            "verify",
            "--file",
            str(target.file_path),
            "--kernel",
            target.kernel_name,
        ],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc_v.returncode != 0:
        raise RuntimeError(f"kernelguard verify failed for {target.target_id}:\n{proc_v.stderr}")
    bundle = json.loads(proc_v.stdout)
    ir_dict: dict[str, Any] = bundle["ir"]
    go_report: dict[str, Any] = bundle["report"]
    go_ms = float(bundle.get("total_go_ms", 0.0))

    # Stage 2: Parametric Z3 SMT oracle
    z3_res = verify_kernel_parametric(ir_dict, go_report)

    # Combine verdicts fail-closed: only SAFE if both Go and Z3 agree on SAFE.
    go_verdict = str(go_report["verdict"])
    if go_verdict == "UNSUPPORTED_FAIL_CLOSED" or z3_res.verdict == "UNSUPPORTED_FAIL_CLOSED":
        final_verdict = "UNSUPPORTED_FAIL_CLOSED"
    elif go_verdict == "UNSAFE" or z3_res.verdict == "UNSAFE":
        final_verdict = "UNSAFE"
    else:
        final_verdict = "SAFE"

    # Stage 3: Emit and independently verify standalone zero-axiom Pure-Init Lean 4.37.0 proof object.
    lean_verified = False
    lean_zero_ax = False
    lean_ms = 0.0
    lean_theorem = ""
    lean_cert_path = ""

    if final_verdict in {"SAFE", "UNSAFE"}:
        cert_file = certs_dir / f"{target.target_id}.lean"
        emit_cmd = [
            str(binary),
            "emit-lean",
            "--file",
            str(target.file_path),
            "--kernel",
            target.kernel_name,
            "--out",
            str(cert_file),
        ]
        tmp_witness_path: Path | None = None
        try:
            if z3_res.primary_witness:
                with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", encoding="utf-8", delete=False
                ) as tf:
                    json.dump(z3_res.primary_witness, tf)
                    tmp_witness_path = Path(tf.name)
                emit_cmd.extend(["--witness-json", str(tmp_witness_path)])
            proc_e = subprocess.run(
                emit_cmd,
                env=_cpu_env(),
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        finally:
            if tmp_witness_path is not None and tmp_witness_path.exists():
                tmp_witness_path.unlink(missing_ok=True)

        if proc_e.returncode != 0:
            raise RuntimeError(f"kernelguard emit-lean failed for {target.target_id}:\n{proc_e.stderr}")
        emit_meta = json.loads(proc_e.stdout)
        lean_theorem = str(emit_meta["theorem_name"])
        lean_cert_path = _rel_posix(cert_file)
        lean_verified, lean_zero_ax, lean_ms, lean_out = verify_lean_cert_standalone(cert_file, lean_theorem)
        if not lean_verified or not lean_zero_ax:
            raise RuntimeError(
                f"Lean 4.37.0 zero-axiom gate failed for {target.target_id} ({cert_file}):\n{lean_out}"
            )

    wf_rules = [str(v.get("rule", "")) for v in (go_report.get("wf_violations") or [])]
    preconds = [str(p.get("expr", "")) for p in (go_report.get("preconditions") or [])]

    return KernelAuditReceipt(
        cohort=target.cohort,
        target_id=target.target_id,
        repo_label=target.repo_label,
        kernel_name=target.kernel_name,
        source_file=_rel_posix(target.file_path),
        source_sha256=str(go_report.get("source_sha256", "")),
        category=target.category,
        expected_verdict=target.expected_verdict,
        go_verdict=go_verdict,
        z3_verdict=z3_res.verdict,
        final_verdict=final_verdict,
        go_z3_parity=z3_res.go_z3_parity,
        matches_expected=(final_verdict == target.expected_verdict),
        go_ms=go_ms,
        z3_ms=z3_res.z3_ms,
        lean_ms=lean_ms,
        lean_verified=lean_verified,
        lean_zero_axioms=lean_zero_ax,
        lean_theorem=lean_theorem,
        lean_cert_path=lean_cert_path,
        active_barriers=len(go_report.get("active_barriers") or []),
        ordered_conflicts=int(go_report.get("ordered_count", 0)),
        unordered_conflicts=int(go_report.get("unordered_count", 0)),
        wf_violations=wf_rules,
        preconditions=preconds,
        z3_witness=z3_res.primary_witness,
        description=target.description,
    )


def run_retract_benchmark(
    targets: Sequence[KernelAuditTarget],
    *,
    trajectories: int = 100,
    edits_per_trajectory: int = 20,
    seed: int = 20261215,
    go_bin: Path | None = None,
) -> dict[str, Any]:
    """Invoke Go `kernelguard retract-bench` across real lifted Cohort A+B + fused kernels."""
    binary = go_bin or ensure_go_binary()
    manifest_items = [
        {"label": t.target_id, "file": str(t.file_path), "kernel": t.kernel_name}
        for t in targets
        if t.expected_verdict == "SAFE"
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(manifest_items, tf)
        manifest_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [
                str(binary),
                "retract-bench",
                "--manifest",
                str(manifest_path),
                "--trajectories",
                str(trajectories),
                "--edits",
                str(edits_per_trajectory),
                "--seed",
                str(seed),
            ],
            env=_cpu_env(),
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    finally:
        manifest_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        raise RuntimeError(f"kernelguard retract-bench failed:\n{proc.stderr}")
    return json.loads(proc.stdout)


def check_zero_orphan_lean() -> tuple[bool, int]:
    """Verify zero stray lean processes remain on Windows or POSIX (Wall H2)."""
    if sys.platform == "win32":
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq lean.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln for ln in proc.stdout.splitlines() if "lean.exe" in ln.lower()]
        return len(lines) == 0, len(lines)
    proc = subprocess.run(["pgrep", "-x", "lean"], capture_output=True, text=True, check=False)
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    return len(lines) == 0, len(lines)


def check_ollama_zero_vram() -> tuple[bool, int]:
    """Verify Ollama reports size_vram == 0 across all loaded models (Wall H1)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:11434/api/ps", timeout=2) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        total_vram = sum(int(m.get("size_vram", 0)) for m in payload.get("models", []))
        return total_vram == 0, total_vram
    except OSError:
        # Ollama daemon not running -> 0 B VRAM allocated.
        return True, 0


def receipt_to_dict(r: KernelAuditReceipt) -> dict[str, Any]:
    """Serialize a KernelAuditReceipt to a plain JSON-safe dictionary."""
    return asdict(r)
