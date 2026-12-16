# SPDX-License-Identifier: MIT
"""Drop-In Python & NVRTC/PyTorch/CuPy Verification Shim for KernelGuard (0 B GPU, Fail-Closed).

Slashes external adoption switching cost by letting developers wrap any `.cu` file or
inline CUDA/NVRTC source string in a single line:

    from kernelguard import guard_cuda_source, verify_file
    safe_src = guard_cuda_source(cuda_source)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from kernelguard.cohorts import KernelAuditTarget
from kernelguard.orchestrator import (
    KernelAuditReceipt,
    _cpu_env,
    audit_single_target,
    ensure_go_binary,
)
from kernelguard.z3_oracle import verify_kernel_parametric

_GLOBAL_KERNEL_RE = re.compile(
    r"__global__\s+(?:__launch_bounds__\s*\([^)]*\)\s*)?void\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(",
    re.MULTILINE,
)

# In-process SHA-256 verification cache: (source_sha256, kernel_name, require_lean) -> receipt
_VERIFY_CACHE: dict[tuple[str, str, bool], KernelAuditReceipt] = {}


class KernelGuardViolationError(RuntimeError):
    """Raised by `guard_cuda_source` when a kernel is UNSAFE or UNSUPPORTED_FAIL_CLOSED."""

    def __init__(self, message: str, receipts: list[KernelAuditReceipt]) -> None:
        super().__init__(message)
        self.receipts = receipts


def clear_verify_cache() -> None:
    """Clear the in-process SHA-256 verification cache."""
    _VERIFY_CACHE.clear()


def discover_cuda_kernels(source: str) -> list[str]:
    """Return ordered unique `__global__ void <name>(` kernel names found in CUDA source."""
    seen: set[str] = set()
    out: list[str] = []
    for match in _GLOBAL_KERNEL_RE.finditer(source):
        name = match.group(1)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def _fast_two_stage_verify(
    file_path: Path,
    kernel_name: str,
    *,
    go_bin: Path | None = None,
) -> KernelAuditReceipt:
    """Run Go DRed-HB + Z3 parametric oracle without Lean cert emission (~70ms p50, fail-closed)."""
    binary = go_bin or ensure_go_binary()
    proc_v = subprocess.run(
        [str(binary), "verify", "--file", str(file_path), "--kernel", kernel_name],
        env=_cpu_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    if proc_v.returncode != 0:
        raise RuntimeError(f"kernelguard verify failed for {kernel_name}:\n{proc_v.stderr}")

    bundle = json.loads(proc_v.stdout)
    ir_dict: dict[str, Any] = bundle["ir"]
    go_report: dict[str, Any] = bundle["report"]
    go_ms = float(bundle.get("total_go_ms", 0.0))

    z3_res = verify_kernel_parametric(ir_dict, go_report)
    go_verdict = str(go_report["verdict"])
    if go_verdict == "UNSUPPORTED_FAIL_CLOSED" or z3_res.verdict == "UNSUPPORTED_FAIL_CLOSED":
        final_verdict = "UNSUPPORTED_FAIL_CLOSED"
    elif go_verdict == "UNSAFE" or z3_res.verdict == "UNSAFE":
        final_verdict = "UNSAFE"
    else:
        final_verdict = "SAFE"

    wf_rules = [str(v.get("rule", "")) for v in (go_report.get("wf_violations") or [])]
    preconds = [str(p.get("expr", "")) for p in (go_report.get("preconditions") or [])]

    return KernelAuditReceipt(
        cohort="SHIM",
        target_id=f"SHIM_{kernel_name}",
        repo_label=file_path.parent.name,
        kernel_name=kernel_name,
        source_file=str(file_path),
        source_sha256=str(go_report.get("source_sha256", "")),
        category="dropin_shim",
        expected_verdict=final_verdict,
        go_verdict=go_verdict,
        z3_verdict=z3_res.verdict,
        final_verdict=final_verdict,
        go_z3_parity=z3_res.go_z3_parity,
        matches_expected=True,
        go_ms=go_ms,
        z3_ms=z3_res.z3_ms,
        lean_ms=0.0,
        lean_verified=False,
        lean_zero_axioms=False,
        lean_theorem="",
        lean_cert_path="",
        active_barriers=len(go_report.get("active_barriers") or []),
        ordered_conflicts=int(go_report.get("ordered_count", 0)),
        unordered_conflicts=int(go_report.get("unordered_count", 0)),
        wf_violations=wf_rules,
        preconditions=preconds,
        z3_witness=z3_res.primary_witness,
        description="Drop-in 2-stage Go DRed-HB + Z3 verification receipt",
    )


def verify_file(
    file_path: str | Path,
    kernel: str | None = None,
    *,
    emit_lean_dir: str | Path | None = None,
    require_lean: bool = False,
    cache: bool = True,
    go_bin: Path | None = None,
) -> list[KernelAuditReceipt]:
    """Verify one or all `__global__` CUDA kernels in a `.cu` file (0 B GPU, fail-closed).

    When `emit_lean_dir` is given or `require_lean=True`, emits and independently checks
    standalone zero-axiom Pure-Init Lean 4.37.0 proof objects for each SAFE/UNSAFE kernel.
    """
    path = Path(file_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"CUDA file not found: {path}")

    source = path.read_text(encoding="utf-8")
    src_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    kernels = [kernel] if kernel else discover_cuda_kernels(source)
    if not kernels:
        raise ValueError(f"No `__global__ void <name>(` kernels discovered in {path}")

    do_lean = require_lean or (emit_lean_dir is not None)
    receipts: list[KernelAuditReceipt] = []

    for kname in kernels:
        cache_key = (src_sha, kname, do_lean)
        if cache and not emit_lean_dir and cache_key in _VERIFY_CACHE:
            receipts.append(_VERIFY_CACHE[cache_key])
            continue

        if do_lean:
            with tempfile.TemporaryDirectory(prefix="kg_lean_cert_") as tmp_dir:
                target_dir = Path(emit_lean_dir).resolve() if emit_lean_dir is not None else Path(tmp_dir)
                target = KernelAuditTarget(
                    cohort="SHIM",
                    target_id=f"SHIM_{kname}",
                    repo_label=path.parent.name,
                    file_path=path,
                    kernel_name=kname,
                    category="dropin_shim",
                    expected_verdict="SAFE",
                    description="Drop-in 3-stage Go + Z3 + Lean 4.37.0 verification",
                )
                receipt = audit_single_target(target, certs_dir=target_dir, go_bin=go_bin)
        else:
            receipt = _fast_two_stage_verify(path, kname, go_bin=go_bin)

        if cache and not emit_lean_dir:
            _VERIFY_CACHE[cache_key] = receipt
        receipts.append(receipt)

    return receipts


def verify_cuda_source(
    source: str,
    kernel: str | None = None,
    *,
    emit_lean_dir: str | Path | None = None,
    require_lean: bool = False,
    cache: bool = True,
    go_bin: Path | None = None,
) -> list[KernelAuditReceipt]:
    """Verify an inline CUDA/NVRTC source string (PyTorch `load_inline` / CuPy `RawKernel` drop-in)."""
    src_sha = hashlib.sha256(source.encode("utf-8")).hexdigest()
    kernels = [kernel] if kernel else discover_cuda_kernels(source)
    if not kernels:
        raise ValueError("No `__global__ void <name>(` kernels discovered in inline CUDA source")

    do_lean = require_lean or (emit_lean_dir is not None)
    if cache and not emit_lean_dir and all((src_sha, k, do_lean) in _VERIFY_CACHE for k in kernels):
        return [_VERIFY_CACHE[(src_sha, k, do_lean)] for k in kernels]

    with tempfile.TemporaryDirectory(prefix="kg_inline_cu_") as tmp:
        cu_path = Path(tmp) / "inline_kernel.cu"
        cu_path.write_text(source, encoding="utf-8", newline="\n")
        return verify_file(
            cu_path,
            kernel=kernel,
            emit_lean_dir=emit_lean_dir,
            require_lean=require_lean,
            cache=cache,
            go_bin=go_bin,
        )


def guard_cuda_source(
    source: str,
    kernel: str | None = None,
    *,
    emit_lean_dir: str | Path | None = None,
    require_lean: bool = False,
    allow_unsupported: bool = False,
    cache: bool = True,
) -> str:
    """Drop-in NVRTC / PyTorch / CuPy compile gate: returns `source` iff SAFE, else raises."""
    receipts = verify_cuda_source(
        source,
        kernel=kernel,
        emit_lean_dir=emit_lean_dir,
        require_lean=require_lean,
        cache=cache,
    )
    failing = [
        r
        for r in receipts
        if r.final_verdict == "UNSAFE"
        or (r.final_verdict == "UNSUPPORTED_FAIL_CLOSED" and not allow_unsupported)
    ]
    if failing:
        details = "; ".join(
            f"{r.kernel_name}={r.final_verdict} (wf={r.wf_violations}, witness={r.z3_witness})"
            for r in failing
        )
        raise KernelGuardViolationError(f"KernelGuard blocked compilation: {details}", receipts=receipts)
    return source
