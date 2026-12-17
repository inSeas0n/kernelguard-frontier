# SPDX-License-Identifier: MIT
"""KernelGuard Proof-Carrying GPU Kernel Verifier (Go DRed-HB + Z3 + Pure-Init Lean 4.37.0)."""

from __future__ import annotations

from kernelguard.orchestrator import KernelAuditReceipt
from kernelguard.shim import (
    KernelGuardViolationError,
    clear_verify_cache,
    discover_cuda_kernels,
    guard_cuda_source,
    verify_cuda_source,
    verify_file,
)

__all__ = [
    "KernelAuditReceipt",
    "KernelGuardViolationError",
    "__version__",
    "clear_verify_cache",
    "discover_cuda_kernels",
    "guard_cuda_source",
    "verify_cuda_source",
    "verify_file",
]
__version__ = "1.1.0"
